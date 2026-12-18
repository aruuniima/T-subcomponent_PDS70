#!/usr/bin/env python3

"""
Author: arunima
date: 24 august 2026
Estimate Chronostar component-parameter uncertainties from a fitted output.

The script evaluates the local Hessian of the component negative log-likelihood
with the final membership probabilities held fixed. It reports formal
curvature-based uncertainties, Hessian diagnostics, parameter correlations, and
finite-difference step-size stability.
USAGE:
python uncertainty.py \
    aug_data_results/2comp_BIC20323.9 \
    new_data/data_all.npy \
    --component 1 \
    --stability

"""

import os
import argparse
import numpy as np
from pathlib import Path

from chronostar.component.spherespacetimecomponent import SphereSpaceTimeComponent
from chronostar.traceorbit import trace_epicyclic_orbit


PARAMETER_NAMES = (
    "x_birth",
    "y_birth",
    "z_birth",
    "u_birth",
    "v_birth",
    "w_birth",
    "sigma_xyz",
    "sigma_uvw",
    "age",
)

DEFAULT_SCALES = np.array(
    [50.0, 50.0, 50.0, 5.0, 5.0, 5.0, 5.0, 2.0, 10.0],
    dtype=float,
)


def numerical_hessian(func, x, steps):
    """Estimate a scalar-function Hessian using central differences."""
    x = np.asarray(x, dtype=float)
    steps = np.asarray(steps, dtype=float)
    n = len(x)
    hessian = np.zeros((n, n), dtype=float)
    f0 = float(func(x))

    for i in range(n):
        ei = np.zeros(n)
        ei[i] = steps[i]
        hessian[i, i] = (
            float(func(x + ei)) - 2.0 * f0 + float(func(x - ei))
        ) / steps[i] ** 2

        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = steps[j]
            value = (
                float(func(x + ei + ej))
                - float(func(x + ei - ej))
                - float(func(x - ei + ej))
                + float(func(x - ei - ej))
            ) / (4.0 * steps[i] * steps[j])
            hessian[i, j] = value
            hessian[j, i] = value

    return 0.5 * (hessian + hessian.T)


def component_hessian_uncertainty(
    component,
    X,
    resp,
    scales=None,
    relative_step=1e-4,
):
    """Estimate local Hessian covariance for one fitted component."""
    theta_best = np.array(component.get_parameters(), dtype=float, copy=True)
    if theta_best.shape != (9,):
        raise ValueError(f"Expected nine parameters, got {theta_best.shape}")

    if scales is None:
        scales = DEFAULT_SCALES.copy()
    else:
        scales = np.array(scales, dtype=float, copy=True)
    if scales.shape != (9,):
        raise ValueError("scales must contain nine values")

    q_best = theta_best / scales

    def scaled_loss(q):
        return component.loss(q * scales, X, resp)

    hessian_q = numerical_hessian(
        scaled_loss,
        q_best,
        np.full(9, relative_step),
    )
    if not np.all(np.isfinite(hessian_q)):
        raise ValueError("Hessian contains non-finite values")

    eigenvalues = np.linalg.eigvalsh(hessian_q)
    if np.min(eigenvalues) <= 0:
        raise ValueError(
            "Hessian is not positive definite; "
            f"minimum eigenvalue={np.min(eigenvalues):.6e}"
        )

    covariance_q = np.linalg.inv(hessian_q)
    scale_matrix = np.diag(scales)
    covariance = scale_matrix @ covariance_q @ scale_matrix
    errors = np.sqrt(np.diag(covariance))
    condition_number = np.linalg.cond(hessian_q)
    singular_values = np.linalg.svd(hessian_q, compute_uv=False)
    correlation = covariance / np.outer(errors, errors)

    return {
        "theta_best": theta_best,
        "hessian_scaled": hessian_q,
        "covariance": covariance,
        "errors": errors,
        "age": theta_best[8],
        "age_error": errors[8],
        "eigenvalues": eigenvalues,
        "singular_values": singular_values,
        "condition_number": condition_number,
        "correlation": correlation,
    }

def load_inputs(output_dir, component_index, data_path):
    """Load a fitted component, responsibilities, and original Chronostar X."""
    output_dir = Path(output_dir)
    if 'final' in str(output_dir):
        component_path = output_dir/f"comp_0{component_index:02d}_params.npy"
    else:
        component_path = output_dir / f"comp_0{component_index:02d}" / "params.npy"
    memberships_path = output_dir / "memberships.npy"

    if not component_path.exists():
        raise FileNotFoundError(component_path)
        # component_path = output_dir/f"comp_0{component_index:02d}_params.npy"
        # if not component_path.exists():
                # raise FileNotFoundError(component_path)
    if not memberships_path.exists():
        raise FileNotFoundError(memberships_path)
    if not Path(data_path).exists():
        raise FileNotFoundError(data_path)

    params = np.load(component_path)
    memberships = np.load(memberships_path)
    X = np.load(data_path)

    if memberships.ndim != 2:
        raise ValueError(f"Expected 2D memberships, got {memberships.shape}")
    if component_index >= memberships.shape[1]:
        raise IndexError("component_index exceeds membership columns")
    if len(X) != len(memberships):
        raise ValueError(
            f"X and memberships have different lengths: {len(X)} vs {len(memberships)}"
        )
    return params, memberships[:, component_index], X


def print_result(result, tested_steps=None):
    print("\nBest-fitting parameters and formal uncertainties")
    print("=" * 58)
    for name, value, error in zip(
        PARAMETER_NAMES,
        result["theta_best"],
        result["errors"],
    ):
        print(f"{name:>12s}: {value: .6f} +/- {error:.6f}")

    print(f"\nAge = {result['age']:.6f} +/- {result['age_error']:.6f} Myr")
    print(f"Condition number: {result['condition_number']:.6e}")
    print(f"Minimum Hessian eigenvalue: {result['eigenvalues'].min():.6e}")
    print(f"Maximum Hessian eigenvalue: {result['eigenvalues'].max():.6e}")

    print("\nHessian eigenvalues:")
    print(result["eigenvalues"])
    print("\nSingular values:")
    print(result["singular_values"])

    print("\nCorrelation matrix:")
    print(np.array2string(result["correlation"], precision=3, suppress_small=True))

    if tested_steps:
        print("\nFinite-difference step-size stability")
        print("=" * 58)
        for step, value in tested_steps:
            print(
                f"step={step:.1e} | age={value['age']:.6f} | "
                f"age_err={value['age_error']:.6f} | "
                f"condition={value['condition_number']:.6e}"
            )

def main():
    parser = argparse.ArgumentParser(
        description="Estimate formal Chronostar age uncertainties."
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Chronostar output directory containing memberships.npy and comp_0XX/params.npy/ or for the final chronostar full run output you have memberships.npy and comp_000_params.npy in the same output directory",
    )
    parser.add_argument(
        "data_path",
        type=Path,
        help="Exact data_all.npy file used in the Chronostar fit",
    )
    parser.add_argument(
        "--component",
        type=int,
        default=0,
        help="Component index, default: 0",
    )
    parser.add_argument(
        "--max-age",
        type=float,
        default=200.0,
        help="Chronostar maximum age, default: 200 Myr",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=1e-4,
        help="Relative finite-difference step, default: 1e-4",
    )
    parser.add_argument(
        "--stability",
        action="store_true",
        help="Repeat the calculation for several finite-difference steps",
    )
    args = parser.parse_args()

    SphereSpaceTimeComponent.configure(
        stellar_uncertainties=True,
        trace_orbit_func=trace_epicyclic_orbit,
        max_age=args.max_age,
    )

    params, resp, X = load_inputs(
        args.output_dir,
        args.component,
        args.data_path,
    )

    component = SphereSpaceTimeComponent(params=params)
    component.trace_orbit_func = trace_epicyclic_orbit

    steps = [args.step]
    if args.stability:
        steps = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5]

    tested = []
    main_result = None
    for step in steps:
        current = component_hessian_uncertainty(
            component=component,
            X=X,
            resp=resp,
            relative_step=step,
        )
        tested.append((step, current))
        if np.isclose(step, args.step):
            main_result = current

    if main_result is None:
        main_result = tested[0][1]

    print_result(main_result, tested if args.stability else None)

    component_dir = (
        Path(args.output_dir)
        / f"comp_0{args.component:02d}"
    )

    component_dir.mkdir(parents=True, exist_ok=True)

    save_prefix = component_dir / "age_uncertainty"

    arrays_to_save = {
        "_hessian_scaled.npy": main_result["hessian_scaled"],
        "_covariance.npy": main_result["covariance"],
        "_correlation.npy": main_result["correlation"],
        "_errors.npy": main_result["errors"],
        "_eigenvalues.npy": main_result["eigenvalues"],
        "_singular_values.npy": main_result["singular_values"],
    }

    for suffix, array in arrays_to_save.items():
        np.save(
            save_prefix.parent
            / f"{save_prefix.name}{suffix}",
            array,
        )

    summary_path = component_dir / "age_uncertainty_summary.txt"

    with open(summary_path, "w") as file:
        file.write("Chronostar age uncertainty summary\n")
        file.write("=" * 50 + "\n")
        file.write(f"Component: {args.component}\n")
        file.write(f"Age: {main_result['age']:.8f} Myr\n")
        file.write(
            f"Age uncertainty: "
            f"{main_result['age_error']:.8f} Myr\n"
        )
        file.write(
            f"Condition number: "
            f"{main_result['condition_number']:.8e}\n"
        )
        file.write(
            f"Minimum Hessian eigenvalue: "
            f"{main_result['eigenvalues'].min():.8e}\n"
        )
        file.write("\nParameter values and uncertainties\n")
        file.write("-" * 50 + "\n")

        for name, value, error in zip(
            PARAMETER_NAMES,
            main_result["theta_best"],
            main_result["errors"],
        ):
            file.write(
                f"{name:>12s}: "
                f"{value:.8f} +/- {error:.8f}\n"
            )

    print(
        f"\nSaved uncertainty outputs to: {component_dir}"
    )
    


if __name__ == "__main__":
    main()