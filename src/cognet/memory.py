"""Historical episodes, experience chunks, and isolated memory snapshots."""

from collections.abc import Iterable
from dataclasses import dataclass, replace

from .config import _require_finite

type ChunkIdentity = tuple[str, str, str, str]


@dataclass(frozen=True, slots=True)
class MemoryReference:
    """Time of a prior experience in simulated seconds, with optional provenance."""

    timestamp: float
    episode_id: str | None = None

    def __post_init__(self) -> None:
        _require_finite("reference timestamp", self.timestamp)


@dataclass(frozen=True, slots=True)
class HistoricalEpisode:
    """A completed troubleshooting event backed by verified feedback."""

    episode_id: str
    timestamp: float
    chunk_type: str
    symptom_pattern: str
    network_context: str
    fault_type: str
    diagnostic_action: str

    def __post_init__(self) -> None:
        _require_finite("episode timestamp", self.timestamp)

    @property
    def identity(self) -> ChunkIdentity:
        return self.symptom_pattern, self.network_context, self.fault_type, self.diagnostic_action


@dataclass(frozen=True, slots=True)
class ExperienceChunk:
    """A symbolic experience and its immutable history of references."""

    chunk_id: str
    chunk_type: str
    symptom_pattern: str
    network_context: str
    fault_type: str
    diagnostic_action: str
    reference_history: tuple[MemoryReference, ...] = ()

    def __post_init__(self) -> None:
        references = tuple(self.reference_history)
        if any(not isinstance(reference, MemoryReference) for reference in references):
            raise TypeError("reference_history must contain MemoryReference values")
        object.__setattr__(self, "reference_history", references)

    @property
    def identity(self) -> ChunkIdentity:
        return self.symptom_pattern, self.network_context, self.fault_type, self.diagnostic_action


@dataclass(frozen=True, slots=True)
class RetrievalCue:
    """Exact-match constraints derived from observations."""

    chunk_type: str
    symptom_pattern: str
    network_context: str

    def matches(self, chunk: ExperienceChunk) -> bool:
        return (
            self.chunk_type == chunk.chunk_type
            and self.symptom_pattern == chunk.symptom_pattern
            and self.network_context == chunk.network_context
        )


class EpisodicMemory:
    """Store chunks and newly recorded episodes independently of the agent."""

    def __init__(self, chunks: Iterable[ExperienceChunk] = ()) -> None:
        self._chunks: dict[ChunkIdentity, ExperienceChunk] = {}
        self._chunk_ids: set[str] = set()
        self._episodes: dict[str, HistoricalEpisode] = {}
        self._next_id = 1
        for chunk in chunks:
            if chunk.identity in self._chunks:
                raise ValueError(f"duplicate chunk identity: {chunk.identity!r}")
            if chunk.chunk_id in self._chunk_ids:
                raise ValueError(f"duplicate chunk ID: {chunk.chunk_id!r}")
            self._chunks[chunk.identity] = chunk
            self._chunk_ids.add(chunk.chunk_id)

    @property
    def chunks(self) -> tuple[ExperienceChunk, ...]:
        """Return an immutable view of the current chunk records."""
        return tuple(self._chunks.values())

    @property
    def episodes(self) -> tuple[HistoricalEpisode, ...]:
        """Return full episode records supplied through verified feedback."""
        return tuple(self._episodes.values())

    def clone(self) -> "EpisodicMemory":
        """Copy the collection while sharing immutable records."""
        snapshot = EpisodicMemory(self.chunks)
        snapshot._episodes = self._episodes.copy()
        snapshot._next_id = self._next_id
        return snapshot

    def record_verified_episode(self, episode: HistoricalEpisode) -> ExperienceChunk:
        """Record one exposure from trusted post-task feedback.

        A retry with the same recorded episode ID and content returns the
        corresponding chunk without appending a second reference.
        """
        previous = self._episodes.get(episode.episode_id)
        chunk = self._chunks.get(episode.identity)
        if previous is not None and previous != episode:
            raise ValueError(f"conflicting episode ID: {episode.episode_id!r}")

        reference = MemoryReference(episode.timestamp, episode.episode_id)
        if chunk is None:
            chunk = ExperienceChunk(
                chunk_id=self._allocate_chunk_id(),
                chunk_type=episode.chunk_type,
                symptom_pattern=episode.symptom_pattern,
                network_context=episode.network_context,
                fault_type=episode.fault_type,
                diagnostic_action=episode.diagnostic_action,
                reference_history=(reference,),
            )
        else:
            if chunk.chunk_type != episode.chunk_type:
                raise ValueError("equivalent experiences must have the same chunk_type")
            if previous is not None:
                return chunk
            chunk = replace(chunk, reference_history=(*chunk.reference_history, reference))

        self._chunks[chunk.identity] = chunk
        self._chunk_ids.add(chunk.chunk_id)
        self._episodes[episode.episode_id] = episode
        return chunk

    def _allocate_chunk_id(self) -> str:
        while True:
            chunk_id = f"chunk-{self._next_id:08d}"
            self._next_id += 1
            if chunk_id not in self._chunk_ids:
                return chunk_id
