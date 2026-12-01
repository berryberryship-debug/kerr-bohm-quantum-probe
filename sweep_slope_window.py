import numpy as np
from kerr_radial import KerrParameters
from integrate_modes import (integrate_carter_radial, compute_conformal_factor_profile,
                             estimate_cauchy_divergence_slope)
print("a    r*max  tail  eps_min_term   slope     R2     n     drift")
for a, rmaxs in [(0.5,[10,20,35]), (0.9,[35,100,200]), (0.99,[35,100,200,400])]:
    for rmax in rmaxs:
        try:
            res = integrate_carter_radial(KerrParameters(1.0,a), r_star_min=-35.0,
                                          r_star_max=float(rmax), num_points=int(40*(rmax+35)))
            q,_ = compute_conformal_factor_profile(res)
            for tail in (0.2, 0.05):
                s = estimate_cauchy_divergence_slope(res, q, tail_fraction=tail)
                print(f"{a:<4} {rmax:<6} {tail:<5} {res.eps_minus_grid[-1]:.3e}  {s['slope']:+.4f}  {s['r2']:.4f}  {int(s['n_points']):<5} {res.wronskian_drift:.1e}")
        except Exception as e:
            print(a, rmax, "ERREUR:", str(e)[:80])
