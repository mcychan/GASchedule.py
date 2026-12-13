from __future__ import annotations

import math
from typing import Generic, Sequence, TypeVar
import numpy as np

from model.Chromosome import Chromosome

TChromosome = TypeVar("TChromosome", bound="Chromosome")


class LévyFlights(Generic[TChromosome]):
    def __init__(self, chromlen: int, bounds=None):
        self._chromlen = chromlen
        self._bounds = bounds
        self._beta = 1.5
        num = math.gamma(1 + self._beta) * math.sin(math.pi * self._beta / 2)
        den = math.gamma((1 + self._beta) / 2) * self._beta * (2 ** ((self._beta - 1) / 2))
        self._σu = (num / den) ** (1 / self._beta)
        self._σv = 1.0

    def optimum(self, localVal: np.ndarray, chromosome: TChromosome) -> np.ndarray:
        local_arr = np.asarray(localVal, dtype=float)
        local_best: TChromosome = chromosome.makeEmptyFromPrototype(None)
        local_best.updatePositions(local_arr)

        if local_best.dominates(chromosome):
            chromosome.updatePositions(local_arr)
            return local_arr

        positions = np.zeros(self._chromlen, dtype=float)
        chromosome.extractPositions(positions)
        return positions

    def updatePosition(
        self,
        chromosome: TChromosome,
        currentPosition: np.ndarray,
        i: int,
        gBest: np.ndarray | None,
    ) -> np.ndarray:
        cur_pos = np.copy(currentPosition[i])
        u = np.random.randn() * self._σu
        v = np.random.randn() * self._σv
        step = u / (np.abs(v) ** (1 / self._beta))

        if gBest is None:
            gBest = np.zeros(self._chromlen, dtype=float)
            chromosome.extractPositions(gBest)
        else:
            gBest = self.optimum(gBest, chromosome)

        step_noise = np.random.normal(size=self._chromlen)
        next_pos = cur_pos + step_noise * 0.01 * step * (cur_pos - gBest)
        currentPosition[i] = self.optimum(next_pos, chromosome)

        return gBest

    def updatePositions(
        self,
        population: Sequence[TChromosome],
        populationSize: int,
        currentPosition: np.ndarray,
        gBest: np.ndarray | None,
    ) -> np.ndarray | None:
        for i in range(populationSize):
            gBest = self.updatePosition(population[i], currentPosition, i, gBest)

        return gBest