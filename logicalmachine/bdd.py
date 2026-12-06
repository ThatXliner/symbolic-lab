from __future__ import annotations

import math
import time

FALSE = 0
TRUE = 1


class BudgetExceeded(Exception):
    pass


class BDD:
    def __init__(self, max_nodes: int = 2_000_000, deadline: float | None = None):
        self.nodes: list[tuple[int, int, int]] = [(1 << 60, -1, -1), (1 << 60, -1, -1)]
        self.unique: dict[tuple[int, int, int], int] = {}
        self.probs: list[float] = []
        self.labels: list[object] = []
        self.max_nodes = max_nodes
        self.deadline = deadline
        self._and: dict = {}
        self._or: dict = {}
        self._not: dict = {}

    def new_var(self, prob: float, label: object = None) -> int:
        self.probs.append(prob)
        self.labels.append(label)
        return len(self.probs) - 1

    def var_node(self, v: int) -> int:
        return self.mk(v, FALSE, TRUE)

    def mk(self, v: int, lo: int, hi: int) -> int:
        if lo == hi:
            return lo
        key = (v, lo, hi)
        u = self.unique.get(key)
        if u is None:
            if len(self.nodes) >= self.max_nodes:
                raise BudgetExceeded(f"the BDD passed {self.max_nodes:,} nodes")
            if self.deadline is not None and not len(self.nodes) & 0xFFF and time.monotonic() > self.deadline:
                raise BudgetExceeded("exact inference ran out of time")
            u = len(self.nodes)
            self.nodes.append(key)
            self.unique[key] = u
        return u

    def level(self, u: int) -> int:
        return self.nodes[u][0]

    def neg(self, u: int) -> int:
        if u <= 1:
            return 1 - u
        r = self._not.get(u)
        if r is None:
            v, lo, hi = self.nodes[u]
            r = self.mk(v, self.neg(lo), self.neg(hi))
            self._not[u] = r
        return r

    def conj(self, u: int, w: int) -> int:
        if u == FALSE or w == FALSE:
            return FALSE
        if u == TRUE:
            return w
        if w == TRUE or u == w:
            return u
        if u > w:
            u, w = w, u
        key = (u, w)
        r = self._and.get(key)
        if r is None:
            vu, lu, hu = self.nodes[u]
            vw, lw, hw = self.nodes[w]
            if vu == vw:
                r = self.mk(vu, self.conj(lu, lw), self.conj(hu, hw))
            elif vu < vw:
                r = self.mk(vu, self.conj(lu, w), self.conj(hu, w))
            else:
                r = self.mk(vw, self.conj(u, lw), self.conj(u, hw))
            self._and[key] = r
        return r

    def disj(self, u: int, w: int) -> int:
        if u == TRUE or w == TRUE:
            return TRUE
        if u == FALSE:
            return w
        if w == FALSE or u == w:
            return u
        if u > w:
            u, w = w, u
        key = (u, w)
        r = self._or.get(key)
        if r is None:
            vu, lu, hu = self.nodes[u]
            vw, lw, hw = self.nodes[w]
            if vu == vw:
                r = self.mk(vu, self.disj(lu, lw), self.disj(hu, hw))
            elif vu < vw:
                r = self.mk(vu, self.disj(lu, w), self.disj(hu, w))
            else:
                r = self.mk(vw, self.disj(u, lw), self.disj(u, hw))
            self._or[key] = r
        return r

    def conj_all(self, items) -> int:
        r = TRUE
        for x in items:
            r = self.conj(r, x)
            if r == FALSE:
                break
        return r

    def disj_all(self, items) -> int:
        r = FALSE
        for x in items:
            r = self.disj(r, x)
            if r == TRUE:
                break
        return r

    def restrict(self, u: int, v: int, value: bool, memo: dict | None = None) -> int:
        if memo is None:
            memo = {}
        if u <= 1:
            return u
        r = memo.get(u)
        if r is not None:
            return r
        uv, lo, hi = self.nodes[u]
        if uv > v:
            r = u
        elif uv == v:
            r = hi if value else lo
        else:
            r = self.mk(uv, self.restrict(lo, v, value, memo), self.restrict(hi, v, value, memo))
        memo[u] = r
        return r

    def wmc(self, u: int, probs: list[float] | None = None) -> float:
        probs = self.probs if probs is None else probs
        memo = {FALSE: 0.0, TRUE: 1.0}
        stack = [u]
        while stack:
            n = stack[-1]
            if n in memo:
                stack.pop()
                continue
            v, lo, hi = self.nodes[n]
            if lo in memo and hi in memo:
                p = probs[v]
                memo[n] = (1.0 - p) * memo[lo] + p * memo[hi]
                stack.pop()
            else:
                if lo not in memo:
                    stack.append(lo)
                if hi not in memo:
                    stack.append(hi)
        return memo[u]

    def support(self, u: int) -> set[int]:
        seen = set()
        out = set()
        stack = [u]
        while stack:
            n = stack.pop()
            if n <= 1 or n in seen:
                continue
            seen.add(n)
            v, lo, hi = self.nodes[n]
            out.add(v)
            stack.append(lo)
            stack.append(hi)
        return out

    def size(self, u: int) -> int:
        seen = set()
        stack = [u]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            if n > 1:
                _, lo, hi = self.nodes[n]
                stack.append(lo)
                stack.append(hi)
        return len(seen)

    def most_probable(self, u: int) -> tuple[float, dict[int, bool]] | None:
        if u == FALSE:
            return None
        nvars = len(self.probs)

        def best_free(v: int) -> float:
            p = self.probs[v]
            return math.log(max(p, 1.0 - p)) if 0.0 < max(p, 1 - p) else -math.inf

        free = [best_free(v) for v in range(nvars)]
        prefix = [0.0]
        for x in free:
            prefix.append(prefix[-1] + x)

        def skipped(a: int, b: int) -> float:
            a = min(a, nvars)
            b = min(b, nvars)
            return prefix[b] - prefix[a + 1] if b > a + 1 else 0.0

        def lvl(n: int) -> int:
            return nvars if n <= 1 else self.nodes[n][0]

        memo: dict[int, tuple[float, int]] = {TRUE: (0.0, -1), FALSE: (-math.inf, -1)}
        stack = [u]
        while stack:
            n = stack[-1]
            if n in memo:
                stack.pop()
                continue
            v, lo, hi = self.nodes[n]
            if lo in memo and hi in memo:
                p = self.probs[v]
                lw = math.log(1 - p) if p < 1 else -math.inf
                hw = math.log(p) if p > 0 else -math.inf
                lo_score = lw + skipped(v, lvl(lo)) + memo[lo][0]
                hi_score = hw + skipped(v, lvl(hi)) + memo[hi][0]
                memo[n] = (hi_score, 1) if hi_score >= lo_score else (lo_score, 0)
                stack.pop()
            else:
                if lo not in memo:
                    stack.append(lo)
                if hi not in memo:
                    stack.append(hi)
        score = memo[u][0] + skipped(-1, lvl(u))
        if score == -math.inf:
            return None
        assign: dict[int, bool] = {v: self.probs[v] >= 0.5 for v in range(nvars)}
        n = u
        while n > 1:
            v, lo, hi = self.nodes[n]
            take_hi = memo[n][1] == 1
            assign[v] = take_hi
            n = hi if take_hi else lo
        return math.exp(score), assign
