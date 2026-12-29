#include "control_plane/coordinator.h"
#include "control_plane/agent.h"
#include "control_plane/collective_selection.h"

#include <gtest/gtest.h>

namespace mooncake {
namespace {

class CoordinatorFixture {
   public:
    CoordinatorFixture() : coordinator(3) {
        for (GlobalRank rank = 0; rank < 3; ++rank) {
            const auto response =
                coordinator.handleRegisterAgent(agent(rank)).response;
            EXPECT_TRUE(response.success);
        }
        for (GlobalRank rank = 0; rank < 3; ++rank) {
            LinkEventReport report;
            report.reporter_rank = rank;
            report.agent_session_id = 100 + rank;
            report.reporter_rank_epoch = 1;
            report.report_id = 1;
            report.events.assign(3, LinkEvent::EventType::Success);
            report.target_rank_epochs.assign(3, 1);
            coordinator.handleLinkEventReport(report);
        }
    }

    static RegisterAgentRequest agent(GlobalRank rank) {
        RegisterAgentRequest request;
        request.rank = rank;
        request.agent_session_id = 100 + rank;
        request.transfer_service_endpoint =
            DeviceTransferEndpoint{4096, 128ull << 20, {}};
        request.collective_workspace_endpoint =
            DeviceCollectiveWorkspaceEndpoint{0, 32ull << 20};
        return request;
    }

    RegisterGroupRequest registration(GlobalRank rank) {
        RegisterGroupRequest request;
        request.rank = rank;
        request.agent_session_id = 100 + rank;
        request.group_bootstrap_id = "test-resolution";
        request.max_group_size = 3;
        request.rank_order = {0, 1};
        return request;
    }

    CentralizedCoordinatorStateMachine coordinator;
};

TEST(GroupResolutionTest, RejectsAmbiguousExactAndHistoricalPrefix) {
    CoordinatorFixture fixture;
    auto short_request = fixture.registration(0);
    auto short_group =
        fixture.coordinator.handleRegisterGroup(short_request).response;
    ASSERT_TRUE(short_group.success) << short_group.reject_reason;
    auto long_request = short_request;
    long_request.rank_order = {0, 1, 2};
    auto long_group =
        fixture.coordinator.handleRegisterGroup(long_request).response;
    ASSERT_TRUE(long_group.success) << long_group.reject_reason;
    ASSERT_NE(short_group.view.group_id, long_group.view.group_id);
    ASSERT_TRUE(fixture.coordinator
                    .handleUnregisterGroup({long_group.view.group_id, 1, 101})
                    .response.success);

    auto replacement = fixture.registration(1);
    replacement.resolve_policy = GroupBootstrapIdResolvePolicy::AttachOrExtend;
    auto result = fixture.coordinator.handleRegisterGroup(replacement).response;
    EXPECT_FALSE(result.success);
    EXPECT_EQ(result.reject_reason, "ambiguous attach or extension target");
}

TEST(GroupResolutionTest, RejectsIncompatibleOrActiveSlot) {
    CoordinatorFixture fixture;
    auto original = fixture.registration(0);
    original.rank_order = {0, 1, 2};
    auto created = fixture.coordinator.handleRegisterGroup(original).response;
    ASSERT_TRUE(created.success) << created.reject_reason;
    auto replacement = fixture.registration(1);
    replacement.resolve_policy = GroupBootstrapIdResolvePolicy::AttachOrExtend;
    EXPECT_FALSE(
        fixture.coordinator.handleRegisterGroup(replacement).response.success);
    ASSERT_TRUE(fixture.coordinator
                    .handleUnregisterGroup({created.view.group_id, 1, 101})
                    .response.success);
    replacement.rank_order = {1, 0};
    EXPECT_FALSE(
        fixture.coordinator.handleRegisterGroup(replacement).response.success);
    replacement.rank_order = {0, 1};
    replacement.max_group_size = 2;
    EXPECT_FALSE(
        fixture.coordinator.handleRegisterGroup(replacement).response.success);
}

TEST(GroupResolutionTest, AcceptsUnregisteredSlotInExtendedOrder) {
    CentralizedCoordinatorStateMachine coordinator(4);
    for (GlobalRank rank = 0; rank < 4; ++rank) {
        auto agent = CoordinatorFixture::agent(rank);
        ASSERT_TRUE(coordinator.handleRegisterAgent(agent).response.success);
    }

    RegisterGroupRequest request;
    request.rank = 0;
    request.agent_session_id = 100;
    request.group_bootstrap_id = "test-prefix";
    request.max_group_size = 4;
    request.rank_order = {0, 1};
    auto created = coordinator.handleRegisterGroup(request).response;
    ASSERT_TRUE(created.success) << created.reject_reason;

    // Rank 3 reserves the complete order before rank 2 has registered.
    request.rank = 3;
    request.agent_session_id = 103;
    request.rank_order = {0, 1, 2, 3};
    request.resolve_policy = GroupBootstrapIdResolvePolicy::AttachOrExtend;
    auto extended = coordinator.handleRegisterGroup(request).response;
    ASSERT_TRUE(extended.success) << extended.reject_reason;
    ASSERT_EQ(extended.view.members[2].status, GroupMemberState::None);

    request.rank = 2;
    request.agent_session_id = 102;
    request.rank_order = {0, 1, 2};
    auto result = coordinator.handleRegisterGroup(request).response;
    ASSERT_TRUE(result.success) << result.reject_reason;
    EXPECT_EQ(result.view.group_id, created.view.group_id);
    EXPECT_EQ(result.view.rank_order, (std::vector<GlobalRank>{0, 1, 2, 3}));
    EXPECT_EQ(result.view.members[2].status, GroupMemberState::Inactive);
}

GroupEndpointInfo deviceEndpoint(uint32_t ring_version = 1) {
    GroupEndpointInfo result;
    auto& endpoint = result.device_collective;
    endpoint.view_epoch_signal_count = 3;
    endpoint.supported_algorithms = {
        DeviceCollectiveAlgorithm::Ring, DeviceCollectiveAlgorithm::Pairwise,
        DeviceCollectiveAlgorithm::Star, DeviceCollectiveAlgorithm::OneShot,
        DeviceCollectiveAlgorithm::Tree, DeviceCollectiveAlgorithm::TwoShot,
        DeviceCollectiveAlgorithm::RecursiveDoubling};
    endpoint.algorithms = {{"ring", ring_version, {}}, {"pairwise", 1, {}},
                           {"star", 1, {}}, {"one_shot", 1, {}},
                           {"tree", 1, {}}, {"two_shot", 1, {}},
                           {"recursive_doubling", 1, {}}};
    endpoint.protocols = {{"simple", 1, {}}, {"ll", 1, {}}};
    return result;
}

TEST(CollectiveCompatibilityTest, SameRulesForBootstrapAndAdmission) {
    GroupView view;
    view.gpu_collective_backend = GpuCollectiveBackend::New;
    view.members.resize(2);
    for (auto& member : view.members) {
        member.status = GroupMemberState::Active;
        member.preferred_gpu_collective_backend = GpuCollectiveBackend::New;
        member.endpoint = deviceEndpoint();
    }
    const DeviceTransferRouteTable routes(
        2, std::vector<DeviceTransferRouteInfo>(2, {true, true, true}));
    const auto selected = selectGpuCollective(view, routes, std::nullopt);
    ASSERT_TRUE(selected.has_value() && selected->has_value());
    view.collective_algorithm_choices = (*selected)->algorithm_choices;
    EXPECT_TRUE(validateCollectiveSelection(view, &routes).has_value());
    view.members[1].endpoint = deviceEndpoint(2);
    EXPECT_FALSE(selectGpuCollective(view, routes, std::nullopt).has_value());
    EXPECT_FALSE(validateCollectiveSelection(view, &routes).has_value());
    view.members[1].status = GroupMemberState::Inactive;
    EXPECT_TRUE(validateCollectiveSelection(view, &routes).has_value());
    view.members[1].status = GroupMemberState::Active;
    view.members[1].endpoint = deviceEndpoint();
    view.members[1].endpoint->device_collective.protocols[0].version = 2;
    EXPECT_FALSE(selectGpuCollective(view, routes, std::nullopt).has_value());
    EXPECT_FALSE(validateCollectiveSelection(view, &routes).has_value());
}

TEST(CollectiveCompatibilityTest, ChecksEveryProviderAndRequiredProtocol) {
    GroupView view;
    view.gpu_collective_backend = GpuCollectiveBackend::New;
    view.members.resize(2);
    for (auto& member : view.members) {
        member.status = GroupMemberState::Active;
        member.preferred_gpu_collective_backend = GpuCollectiveBackend::New;
        member.endpoint = deviceEndpoint();
    }
    const DeviceTransferRouteTable routes(
        2, std::vector<DeviceTransferRouteInfo>(2, {true, true, true}));
    const std::vector<DeviceCollectiveAlgorithmChoice> choices{
        {OpType::AllReduce, 1024, DeviceCollectiveAlgorithm::Ring},
        {OpType::AllToAll, 1024, DeviceCollectiveAlgorithm::Pairwise},
        {OpType::Gather, 1024, DeviceCollectiveAlgorithm::Star},
        {OpType::AllReduce, 1024, DeviceCollectiveAlgorithm::OneShot},
        {OpType::AllReduce, 1024, DeviceCollectiveAlgorithm::Tree},
        {OpType::AllReduce, 1024, DeviceCollectiveAlgorithm::TwoShot},
        {OpType::AllGather, 1024, DeviceCollectiveAlgorithm::RecursiveDoubling}};
    for (size_t i = 0; i < choices.size(); ++i) {
        SCOPED_TRACE(i);
        view.collective_algorithm_choices = {choices[i]};
        view.members[1].endpoint = deviceEndpoint();
        EXPECT_TRUE(validateCollectiveSelection(view, &routes).has_value());
        auto& peer = view.members[1].endpoint->device_collective;
        peer.algorithms[i].version = 2;
        EXPECT_FALSE(validateCollectiveSelection(view, &routes).has_value());
        peer.algorithms[i].version = 1;
        peer.algorithms.push_back(peer.algorithms[i]);
        EXPECT_FALSE(validateCollectiveSelection(view, &routes).has_value());
    }
    view.members[1].endpoint = deviceEndpoint();
    view.collective_algorithm_choices = {choices[3]};
    view.members[1].endpoint->device_collective.protocols[1].version = 2;
    EXPECT_FALSE(validateCollectiveSelection(view, &routes).has_value());
}

class CompatibilityCoordinatorTest : public testing::Test {
   protected:
    CentralizedCoordinatorStateMachine coordinator{3};
    GroupView view;

    static RegisterGroupRequest registration(GlobalRank rank) {
        RegisterGroupRequest request;
        request.rank = rank;
        request.agent_session_id = 100 + rank;
        request.group_bootstrap_id = "compatibility-test";
        request.rank_order = {0, 1};
        request.max_group_size = 3;
        request.preferred_gpu_collective_backend = GpuCollectiveBackend::New;
        return request;
    }

    void SetUp() override {
        for (GlobalRank rank = 0; rank < 3; ++rank) {
            auto agent = CoordinatorFixture::agent(rank);
            ASSERT_TRUE(coordinator.handleRegisterAgent(agent).response.success);
        }
        std::optional<DeviceTransferSnapshot> snapshot;
        for (GlobalRank rank = 0; rank < 2; ++rank) {
            auto registered = coordinator.handleRegisterGroup(registration(rank));
            ASSERT_TRUE(registered.response.success);
            view = registered.response.view;
            for (const auto& effect : registered.effects) {
                if (const auto* push = std::get_if<PushTransferEndpointUpdate>(&effect))
                    snapshot = push->push.snapshot;
            }
        }
        ASSERT_TRUE(snapshot.has_value());
        for (GlobalRank rank : snapshot->participants) {
            TransferEndpointUpdateAck ack;
            ack.rank = rank;
            ack.rank_epoch = snapshot->rank_epochs[rank];
            ack.version = snapshot->version;
            ack.applied = true;
            ack.routes.assign(3, {true, false, false});
            coordinator.handleTransferEndpointUpdateAck(ack);
        }
        for (GlobalRank rank = 0; rank < 3; ++rank) {
            LinkEventReport report;
            report.reporter_rank = rank;
            report.agent_session_id = 100 + rank;
            report.reporter_rank_epoch = 1;
            report.report_id = 1;
            report.events.assign(3, LinkEvent::EventType::Success);
            report.target_rank_epochs.assign(3, 1);
            coordinator.handleLinkEventReport(report);
        }
    }

    auto publish(GlobalRank rank, GroupEndpointInfo endpoint) {
        PublishEndpointRequest request;
        request.rank = rank;
        request.agent_session_id = 100 + rank;
        request.endpoints.push_back({view.group_id, std::move(endpoint)});
        return coordinator.handlePublishEndpoint(request);
    }

    template <class Response>
    static const GroupView* pushed(const CoordinatorApplyResult<Response>& result) {
        for (const auto& effect : result.effects)
            if (const auto* push = std::get_if<PushViewUpdate>(&effect))
                return &push->view;
        return nullptr;
    }

    void bootstrap() {
        ASSERT_TRUE(publish(0, deviceEndpoint()).response.success);
        auto second = publish(1, deviceEndpoint());
        ASSERT_TRUE(second.response.success);
        ASSERT_NE(pushed(second), nullptr);
        view = *pushed(second);
        ASSERT_EQ(view.status, GroupStatus::BootstrapSyncing);
        coordinator.handleViewUpdateAck(view.group_id, 0, view.epoch, true);
        auto ready = coordinator.handleViewUpdateAck(view.group_id, 1, view.epoch, true);
        ASSERT_NE(pushed(ready), nullptr);
        view = *pushed(ready);
        ASSERT_EQ(view.status, GroupStatus::Ready);
    }
};

TEST_F(CompatibilityCoordinatorTest, WaitsForEndpointsThenRejectsBeforePublishing) {
    auto first = publish(0, deviceEndpoint());
    ASSERT_TRUE(first.response.success);
    EXPECT_EQ(pushed(first), nullptr);
    auto second = publish(1, deviceEndpoint(2));
    ASSERT_TRUE(second.response.success);
    const auto* rejected = pushed(second);
    ASSERT_NE(rejected, nullptr);
    ASSERT_EQ(rejected->status, GroupStatus::BootstrapRejected);
    EXPECT_NE(rejected->bootstrap_reject_reason.value_or("").find("ring"),
              std::string::npos);
    EXPECT_TRUE(rejected->collective_algorithm_choices.empty());
    auto rejected_again = coordinator.handleRegisterGroup(registration(0));
    ASSERT_TRUE(rejected_again.response.success);
    EXPECT_EQ(rejected_again.response.view.status, GroupStatus::BootstrapRejected);
    EXPECT_FALSE(publish(0, deviceEndpoint()).response.success);
    EXPECT_TRUE(coordinator.handleUnregisterGroup({view.group_id, 0, 100})
                    .response.success);
    EXPECT_TRUE(coordinator.handleUnregisterGroup({view.group_id, 1, 101})
                    .response.success);
    auto fresh = coordinator.handleRegisterGroup(registration(0));
    ASSERT_TRUE(fresh.response.success);
    EXPECT_NE(fresh.response.view.group_id, view.group_id);
}

TEST_F(CompatibilityCoordinatorTest, RejectsActiveEndpointUpdateAndKeepsReadyView) {
    bootstrap();
    auto bad = publish(0, deviceEndpoint(2));
    EXPECT_FALSE(bad.response.success);
    EXPECT_EQ(pushed(bad), nullptr);
    auto same = coordinator.handleRegisterGroup(registration(0));
    ASSERT_TRUE(same.response.success);
    EXPECT_EQ(same.response.view, view);
}

TEST_F(CompatibilityCoordinatorTest, RejectsIncompatibleJoinBeforeActivation) {
    bootstrap();
    auto joining = registration(2);
    joining.rank_order = {0, 1, 2};
    joining.resolve_policy = GroupBootstrapIdResolvePolicy::AttachOrExtend;
    auto registered = coordinator.handleRegisterGroup(joining);
    ASSERT_TRUE(registered.response.success);
    ASSERT_TRUE(publish(2, deviceEndpoint(2)).response.success);
    ConfirmReadyForActivationRequest confirm;
    confirm.rank = 2;
    confirm.agent_session_id = 102;
    confirm.group_id = view.group_id;
    auto denied = coordinator.handleConfirmReadyForActivation(confirm);
    EXPECT_FALSE(denied.response.success);
    EXPECT_EQ(pushed(denied), nullptr);
    // A short exact registration would create a different group after extension;
    // query the full existing view instead.
    auto existing = joining;
    existing.rank = 0;
    existing.agent_session_id = 100;
    existing.resolve_policy = GroupBootstrapIdResolvePolicy::CreateOrAttach;
    auto retained = coordinator.handleRegisterGroup(existing);
    ASSERT_TRUE(retained.response.success);
    EXPECT_EQ(retained.response.view.status, GroupStatus::Ready);
    EXPECT_TRUE(retained.response.view.members[0].isActive());
    EXPECT_TRUE(retained.response.view.members[1].isActive());
    EXPECT_FALSE(retained.response.view.members[2].isActive());
}

TEST_F(CompatibilityCoordinatorTest, LateAckCannotReviveRejectedBootstrap) {
    ASSERT_TRUE(publish(0, deviceEndpoint()).response.success);
    auto second = publish(1, deviceEndpoint());
    ASSERT_NE(pushed(second), nullptr);
    view = *pushed(second);
    ASSERT_EQ(view.status, GroupStatus::BootstrapSyncing);
    auto denied = publish(0, deviceEndpoint(2));
    EXPECT_FALSE(denied.response.success);
    EXPECT_EQ(pushed(denied), nullptr);
    auto departed = coordinator.handleUnregisterAgent({1, 101});
    ASSERT_TRUE(departed.response.success);
    ASSERT_NE(pushed(departed), nullptr);
    EXPECT_EQ(pushed(departed)->status, GroupStatus::BootstrapRejected);
    EXPECT_EQ(pushed(coordinator.handleViewUpdateAck(view.group_id, 0, view.epoch, true)),
              nullptr);
}

TEST(CollectiveCompatibilityTest, RejectedViewNotInstalledByAgent) {
    AgentStateMachine agent(0, 2);
    GroupView view;
    view.group_id = "terminal-bootstrap";
    view.members.resize(2);
    view.rank_order = {0, 1};
    agent.registerGroup(view);
    view.epoch++;
    view.status = GroupStatus::BootstrapRejected;
    view.bootstrap_reject_reason = "incompatible endpoint";
    auto result = agent.handleViewUpdate({view});
    ASSERT_TRUE(result.has_value());
    ASSERT_EQ(result->size(), 1);
    EXPECT_TRUE(std::holds_alternative<NotifyGroupRejected>(result->front()));
    EXPECT_EQ(agent.getGroupView(view.group_id).status,
              GroupStatus::BootstrapRejected);
}

}  // namespace
}  // namespace mooncake
