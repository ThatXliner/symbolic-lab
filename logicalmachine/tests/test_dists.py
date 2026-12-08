import math
import random
import unittest

from logicalmachine.dists import (beta_cdf, beta_quantile, dirichlet_sample, fit_between, gamma_cdf,
                                  lognormal_from_interval, lognormal_sf)


class Distributions(unittest.TestCase):
    def test_beta_2_2_cdf_is_the_cubic(self):
        for i in range(101):
            x = i / 100
            self.assertAlmostEqual(beta_cdf(x, 2, 2), 3 * x**2 - 2 * x**3, delta=1e-10)

    def test_gamma_with_shape_one_is_the_exponential(self):
        for i in range(1, 200):
            x = i / 20
            self.assertAlmostEqual(gamma_cdf(x, 1, 2.5), 1 - math.exp(-2.5 * x), delta=1e-12)

    def test_gamma_cdf_matches_the_poisson_sum_for_whole_shapes(self):
        # P(Gamma(k, 1) <= x) = P(Poisson(x) >= k)
        for k, x in [(3, 2.0), (10, 12.5), (40, 30.0)]:
            tail = 1 - math.fsum(math.exp(-x) * x**j / math.factorial(j) for j in range(k))
            self.assertAlmostEqual(gamma_cdf(x, k), tail, delta=1e-12)

    def test_between_round_trips_its_quantiles(self):
        for lo, hi in [(0.3, 0.6), (0.01, 0.1), (0.8, 0.99), (0.001, 0.002)]:
            a, b = fit_between(lo, hi)
            self.assertAlmostEqual(beta_quantile(0.05, a, b), lo, delta=1e-6)
            self.assertAlmostEqual(beta_quantile(0.95, a, b), hi, delta=1e-6)

    def test_between_rejects_an_interval_outside_zero_to_one(self):
        with self.assertRaises(ValueError):
            fit_between(0.5, 1.2)

    def test_a_5_to_40_minute_delay_exceeds_10_minutes_71_percent_of_the_time(self):
        mu, sigma = lognormal_from_interval(5, 40)
        self.assertAlmostEqual(lognormal_sf(10, mu, sigma), 0.7083, delta=5e-5)
        self.assertAlmostEqual(lognormal_sf(25, mu, sigma), 0.1837, delta=5e-5)

    def test_dirichlet_draws_sum_to_one(self):
        rng = random.Random(1)
        for _ in range(100):
            self.assertAlmostEqual(sum(dirichlet_sample([0.5, 2, 7], rng)), 1.0, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
