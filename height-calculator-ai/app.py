from typing import List, Optional, Literal
# 6) Regularized curve fit: augment data with a pseudo-point for t50 prior
reg_lambda = 0.02 # gentle pull toward prior
aug_ages = np.concatenate([ages, np.array([t500])])
# pseudo height doesn't matter; we use sigma to encode the prior
aug_heights = np.concatenate([heights, np.array([logistic(t500, Hmin0, Hmax0, k0, t500)])])
sigma = np.concatenate([np.ones_like(ages), np.array([1.0 / reg_lambda])])


p0 = [Hmin0, Hmax0, k0, t500]
bounds = ([Hmin_bounds[0], Hmax_bounds[0], k_bounds[0], t50_bounds[0]],
[Hmin_bounds[1], Hmax_bounds[1], k_bounds[1], t50_bounds[1]])


try:
popt, _ = curve_fit(model, aug_ages, aug_heights, p0=p0, bounds=bounds, sigma=sigma, maxfev=20000)
except Exception:
# Fallback: fit without regularization if it fails
popt, _ = curve_fit(model, ages, heights, p0=p0, bounds=bounds, maxfev=20000)


Hmin, Hmax, k, t50 = map(float, popt)


# 7) Derive puberty start/end and velocity stats
peak_age = float(t50)
# Start/end from window T, then refine end using 1 cm/yr threshold
start_age = float(t50 - T / 2.0)
end_age = float(t50 + T / 2.0)


# Refine end: when velocity drops below 1 cm/yr *after* t50
try:
grid = np.linspace(t50, t50 + 6.0, 301)
v = dlogistic_da(grid, Hmin, Hmax, k, t50)
below = np.where(v < 1.0)[0]
if len(below) > 0:
end_age = float(grid[below[0]])
except Exception:
pass


# Velocity at current age (informative)
v_now = float(dlogistic_da(current_age, Hmin, Hmax, k, t50))


# 8) Provide a grid for plotting
grid_ages = np.linspace(max(5.0, ages.min() - 1.0), min(22.0, ages.max() + 3.0), 150)
grid_heights = logistic(grid_ages, Hmin, Hmax, k, t50)


return FitOut(
params=CurveParams(Hmin=Hmin, Hmax=Hmax, k=k, t50=t50),
tanner_stage_decimal=float(stage),
puberty_start_age=float(start_age),
puberty_end_age=float(end_age),
peak_velocity_age=float(peak_age),
velocity_at_current_age=v_now,
grid_ages=list(map(float, grid_ages)),
grid_heights=list(map(float, grid_heights)),
)


@app.post("/api/predict", response_model=PredictOut)
def api_predict(payload: PredictIn):
Hmin, Hmax, k, t50 = payload.params.Hmin, payload.params.Hmax, payload.params.k, payload.params.t50
if payload.age_years is not None:
h = float(logistic(payload.age_years, Hmin, Hmax, k, t50))
return PredictOut(age_years=float(payload.age_years), height_cm=h)
if payload.height_cm is not None:
a = invert_age_for_height(payload.height_cm, Hmin, Hmax, k, t50)
return PredictOut(age_years=None if a is None else float(a), height_cm=float(payload.height_cm))
return PredictOut()