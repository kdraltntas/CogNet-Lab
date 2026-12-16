from dataclasses import replace

import pytest

from cognet.memory import EpisodicMemory, ExperienceChunk, HistoricalEpisode, MemoryReference


@pytest.fixture
def episode() -> HistoricalEpisode:
    return HistoricalEpisode(
        episode_id="historical-1",
        timestamp=-60.0,
        chunk_type="experience",
        symptom_pattern="remote connectivity failure",
        network_context="routed subnet",
        fault_type="gateway",
        diagnostic_action="inspect gateway",
    )


def test_canonical_identity_contains_only_the_four_design_fields(episode):
    chunk = EpisodicMemory().record_verified_episode(episode)
    expected = ("remote connectivity failure", "routed subnet", "gateway", "inspect gateway")
    assert episode.identity == chunk.identity == expected
    assert replace(chunk, chunk_id="other", chunk_type="other", reference_history=()).identity == expected


def test_equivalent_experiences_merge_and_preserve_provenance(episode):
    memory = EpisodicMemory()
    first = memory.record_verified_episode(episode)
    later = replace(episode, episode_id="historical-2", timestamp=-25.0)
    merged = memory.record_verified_episode(later)

    assert merged.chunk_id == first.chunk_id
    assert memory.chunks == (merged,)
    assert merged.reference_history == (
        MemoryReference(-60.0, "historical-1"),
        MemoryReference(-25.0, "historical-2"),
    )
    assert memory.episodes == (episode, later)


@pytest.mark.parametrize(
    ("field", "new_value"),
    [
        ("symptom_pattern", "local connectivity failure"),
        ("network_context", "switched segment"),
        ("fault_type", "acl"),
        ("diagnostic_action", "inspect route"),
    ],
)
def test_each_identity_field_can_distinguish_chunks(episode, field, new_value):
    memory = EpisodicMemory()
    first = memory.record_verified_episode(episode)
    second = memory.record_verified_episode(
        replace(episode, episode_id="historical-2", **{field: new_value})
    )
    assert first.identity != second.identity
    assert first.chunk_id != second.chunk_id
    assert memory.chunks == (first, second)


def test_clones_isolate_histories_and_episode_records(episode):
    original = EpisodicMemory()
    before = original.record_verified_episode(episode)
    first_case = original.clone()
    second_case = original.clone()
    latest = first_case.record_verified_episode(
        replace(episode, episode_id="historical-2", timestamp=-10)
    )
    original.record_verified_episode(replace(episode, episode_id="historical-3", fault_type="acl"))

    assert first_case.chunks == (latest,)
    assert len(latest.reference_history) == 2
    assert second_case.chunks == (before,)
    assert second_case.episodes == (episode,)
    assert before.reference_history == (MemoryReference(-60, episode.episode_id),)
    assert len(original.chunks) == 2


def test_snapshot_is_safe_when_seed_history_was_built_from_a_list():
    seed_references = [MemoryReference(-10)]
    chunk = ExperienceChunk("seed", "experience", "symptom", "context", "fault", "inspect", seed_references)
    snapshot = EpisodicMemory([chunk]).clone()
    seed_references.append(MemoryReference(-2))
    assert snapshot.chunks[0].reference_history == (MemoryReference(-10),)


def test_episode_retry_is_idempotent_and_conflicting_payload_is_rejected(episode):
    memory = EpisodicMemory()
    first = memory.record_verified_episode(episode)
    assert memory.record_verified_episode(episode) == first
    with pytest.raises(ValueError, match="conflicting episode ID"):
        memory.record_verified_episode(replace(episode, timestamp=-1))
    assert memory.chunks == (first,)
    assert memory.episodes == (episode,)


def test_incompatible_chunk_type_does_not_change_existing_canonical_chunk(episode):
    memory = EpisodicMemory()
    first = memory.record_verified_episode(episode)
    with pytest.raises(ValueError, match="chunk_type"):
        memory.record_verified_episode(replace(episode, episode_id="historical-2", chunk_type="other"))
    assert memory.chunks == (first,)
    assert memory.episodes == (episode,)


@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), -float("inf"), True, "5"])
def test_invalid_timestamps_are_rejected_at_creation(episode, invalid_value):
    with pytest.raises(ValueError, match="reference timestamp must be a finite number"):
        MemoryReference(invalid_value)
    with pytest.raises(ValueError, match="episode timestamp must be a finite number"):
        replace(episode, timestamp=invalid_value)
