from __future__ import annotations

from typing import TYPE_CHECKING, List, Protocol, Sequence, TypeVar, runtime_checkable
import numpy as np

if TYPE_CHECKING:
    from .Configuration import Configuration

TChromosome = TypeVar("TChromosome", bound="Chromosome")


@runtime_checkable
class Chromosome(Protocol[TChromosome]):
    """Structural protocol for genetic/evolutionary algorithm chromosomes."""

    def makeNewFromPrototype(self, positions: List[float] | None = None) -> TChromosome:
        ...

    def makeEmptyFromPrototype(self, bounds: List[int] | None = None) -> TChromosome:
        ...

    @property
    def fitness(self) -> float:
        ...

    @property
    def configuration(self) -> Configuration:
        ...

    def crossover(
        self,
        mother: TChromosome,
        numberOfCrossoverPoints: int,
        crossoverProbability: float,
    ) -> TChromosome:
        ...

    def crossovers(
        self,
        parent: TChromosome,
        r1: TChromosome,
        r2: TChromosome,
        r3: TChromosome,
        etaCross: float,
        crossoverProbability: float,
    ) -> TChromosome:
        ...

    def mutation(self, mutationSize: int, mutationProbability: float) -> None:
        ...

    def getDifference(self, other: TChromosome) -> int:
        ...

    @property
    def diversity(self) -> float:
        ...

    @diversity.setter
    def diversity(self, new_diversity: float) -> None:
        ...

    @property
    def rank(self) -> int:
        ...

    @rank.setter
    def rank(self, new_rank: int) -> None:
        ...

    def extractPositions(self, positions: Sequence[float] | np.ndarray) -> None:
        ...

    def updatePositions(self, positions: Sequence[float] | np.ndarray) -> None:
        ...

    @property
    def objectives(self) -> np.ndarray | Sequence[float]:
        ...

    @property
    def convertedObjectives(self) -> np.ndarray | Sequence[float] | None:
        ...

    def resizeConvertedObjectives(self, numObj: int) -> None:
        ...

    def clone(self) -> TChromosome:
        ...

    def dominates(self, other: TChromosome) -> bool:
        ...
