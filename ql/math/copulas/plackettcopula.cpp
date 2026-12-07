/* -*- mode: c++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*- */

/*
 Copyright (C) 2010 Hachemi Benyahia
 Copyright (C) 2010 DeriveXperts SAS

 This file is part of QuantLib, a free-software/open-source library
 for financial quantitative analysts and developers - http://quantlib.org/

 QuantLib is free software: you can redistribute it and/or modify it
 under the terms of the QuantLib license.  You should have received a
 copy of the license along with this program; if not, please email
 <quantlib-dev@lists.sf.net>. The license is also available online at
 <https://www.quantlib.org/license.shtml>.

 This program is distributed in the hope that it will be useful, but WITHOUT
 ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 FOR A PARTICULAR PURPOSE.  See the license for more details.
*/

#include <ql/errors.hpp>
#include <ql/math/copulas/plackettcopula.hpp>
#include <ql/math/functional.hpp>
#include <algorithm>
#include <cmath>

namespace QuantLib {

    namespace {

        // The inputs are nonnegative square roots of terms in a discriminant.
        // Scale before squaring so their norm is not lost in a very small tail.
        Real scaledNorm(Real a, Real b, Real c = 0.0) {
            const Real scale = std::max({a, b, c});
            if (scale == 0.0)
                return 0.0;
            return scale * std::sqrt(squared(a / scale) + squared(b / scale) + squared(c / scale));
        }

    }

    PlackettCopula::PlackettCopula(Real theta) : theta_(theta)
    {
        QL_REQUIRE(theta >= 0.0,
                   "theta (" << theta << ") must be greater or equal to 0");
        QL_REQUIRE(theta != 1.0,
                   "theta (" << theta << ") must be different from 1");
    }

    Real PlackettCopula::operator()(Real x, Real y) const
    {
        QL_REQUIRE(x >= 0.0 && x <=1.0 ,
                   "1st argument (" << x << ") must be in [0,1]");
        QL_REQUIRE(y >= 0.0 && y <=1.0 ,
                   "2nd argument (" << y << ") must be in [0,1]");
        const Real u = std::min(x, y), v = std::max(x, y);
        if (u == 0.0 || v == 1.0)
            return u;

        // Evaluate u + v - 1 without rounding an intermediate sum near 1.
        const Real sumMinusOne = v >= 0.5 ? Real(u - (1.0 - v))
                                          : Real((u - v) + (2.0 * v - 1.0));
        const Real lower = std::max(Real(0.0), sumMinusOne);
        if (theta_ == 0.0)
            return lower;

        Real c;
        if (theta_ > 1.0) {
            // Scale the quadratic by theta, rationalize its smaller root, and
            // expand the discriminant into nonnegative terms.
            const Real t = 1.0 / theta_, w = 1.0 - t;
            const Real a = t + w * (u + v);
            const Real crossing = u * (1.0 - v) + v * (1.0 - u);
            const Real diagonal = w * (v - u);
            Real discriminant;
            if (a >= 1.0e-140) {
                // Ordinary range: underflow in an individual squared term
                // cannot affect the CDF at double precision on this scale.
                discriminant = std::sqrt(squared(diagonal) + 2.0 * w * t * crossing + squared(t));
            } else {
                const Real b = std::sqrt(2.0 * w) * std::sqrt(t) * std::sqrt(crossing);
                discriminant = scaledNorm(diagonal, b, t);
            }
            c = u * (2.0 * v / (a + discriminant));
        } else {
            const Real w = 1.0 - theta_;
            const Real a = theta_ - w * sumMinusOne;
            const Real bSquared = 4.0 * w * theta_ * u * v;
            if (bSquared >= 1.0e-280) {
                const Real discriminant = std::sqrt(squared(a) + bSquared);
                // Only rationalize when subtraction would lose precision.
                if (a >= 0.0)
                    c = u * ((2.0 * theta_ * v) / (a + discriminant));
                else
                    c = (discriminant - a) / (2.0 * w);
            } else {
                // Form the square root directly and keep both factors of b
                // separate when rationalizing, including at subnormal theta.
                const Real b = 2.0 * std::sqrt(w) * std::sqrt(theta_) * std::sqrt(u) * std::sqrt(v);
                const Real discriminant = scaledNorm(std::fabs(a), b);
                if (a >= 0.0)
                    c = (b / (2.0 * w)) * (b / (a + discriminant));
                else
                    c = (discriminant - a) / (2.0 * w);
            }
        }

        // Roundoff at very strong dependence must not cross the CDF bounds.
        return std::max(lower, std::min(u, c));
    }

}
