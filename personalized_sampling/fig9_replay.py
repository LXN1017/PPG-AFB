"""Post-hoc replay of the schedule in Fig9a_histogram_aligned.xlsx.

Fit uses the recorded logits and states. Replay uses the worksheet's fixed
prior and FCN stream, with the current repository's causal sampling function.
The anonymous five-bit construction is only an algebraic consistency check.
No patient feature reconstruction, model training, or burden prediction.
"""
import argparse
import csv
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_WEIGHTS = HERE / "fig9_posthoc_replay.pt"
if not __package__:
    sys.path.insert(0, str(ROOT))
from personalized_sampling.burden_architecture import Policy, sampling_history, cfg
from analysis.fig9_workbook import transitions

REV = "e77ef1bf029c1efd7cf3f07a6b34e884f2cd297f"
PURPOSE = "post_hoc_worksheet_replay_only"
POINTS = np.array([1, 1, 1, 2, 2])
BITS = np.array(list(itertools.product((0, 1), repeat=5)))
SCORES = BITS @ POINTS
N, T = 120, 72


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hourly(workbook):
    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    try:
        rows = wb["逐小时明细"].iter_rows(values_only=True)
        require(tuple(next(rows)) == ("显示行","小时","ECG_AF","FCN_AF","已测","FN","FP","采样概率",
                                     "logit","平滑历史","间隔_小时","HATCH","临床先验"), "Unexpected columns")
        sheet = np.array(list(rows), dtype=np.float64)
    finally:
        wb.close()
    require(sheet.shape == (N*T, 13) and np.isfinite(sheet).all(), "Invalid hourly sheet")
    sheet = sheet[np.lexsort((sheet[:, 1], sheet[:, 0]))].reshape(N,T,13)
    require(np.all(sheet[:,:,0] == np.arange(1,N+1)[:,None]) and
            np.all(sheet[:,:,1] == np.arange(1,T+1)), "Invalid row or hour numbering")
    return sheet


def prior_logits(u):
    require(np.all((u > 0) & (u < 1)), "Invalid prior")
    return np.log(u) - np.log1p(-u)


def fit(workbook):
    sheet = hourly(workbook)
    # Hour one is forced. The next 8,520 rows provide overdetermined linear equations.
    history, gap, logit = [sheet[:,1:,k].ravel() for k in (9,10,8)]
    design = np.column_stack([np.ones_like(history), history, gap / T])
    coefficients, _, rank, _ = np.linalg.lstsq(design, logit, rcond=None)
    require(rank == 3, "Underdetermined decision function")
    coefficients = coefficients.round(10)
    err = float(np.max(np.abs(design @ coefficients - logit)))
    require(err < 1e-9 and (coefficients[1:] > 0).all(), "Logits do not fit the policy")

    # Recover two unordered sets of coefficients, without assigning clinical names.
    score = sheet[:,0,11]
    logits = prior_logits(sheet[:,0,12]).round(9)
    def group(k):
        return set(logits[score == k].tolist())
    intercept, = group(0)
    one = sorted(v - intercept for v in group(1))
    pair_sums = {a+b for a,b in itertools.combinations(one,2)}
    two = sorted({v-intercept for v in group(2)} - pair_sums)
    require(len(one)==3 and len(two)==2, "Anonymous coefficient sets are not identifiable")
    # Stable inverse of softplus. Avoid exp(100) in float32.
    w = torch.tensor(coefficients[1:], dtype=torch.float64)
    state = {
        "prior_bias": torch.tensor(intercept, dtype=torch.float32),
        "w_prior": torch.tensor(one + two, dtype=torch.float32),
        "bias": torch.tensor(float(coefficients[0]), dtype=torch.float32),
        "raw": (w + torch.log(-torch.expm1(-w))).float(),
    }
    return {
        "purpose": PURPOSE, "repository_commit": REV, "workbook_sha256": digest(workbook),
        "source": "Inverted from worksheet logit, smoothed history, gap, HATCH and prior columns.",
        "limitations": "Single replay policy. No original training folds or clinical feature order. "
                       "Anonymous slots are algebraic witnesses only. No Transformer weights.",
        "input_order": ["one_point_a","one_point_b","one_point_c","two_point_a","two_point_b"],
        "threshold": float(cfg["threshold"]), "gamma": float(cfg["gamma"]),
        "alpha": 1.0, "max_logit_fit_residual": err, "policy": state,
    }


def inputs(workbook):
    # Read just the fixed per-row priors and the FCN stream. No ECG, stored
    # masks, predicted scores, smoothed histories or gaps are used here.
    wb = openpyxl.load_workbook(workbook, read_only=True, data_only=True)
    try:
        def ordered(tab, last):
            rows = list(wb[tab].iter_rows(min_row=8, max_row=7+N, min_col=2,
                                           max_col=last, values_only=True))
            rows.sort(key=lambda r:r[0])
            require([r[0] for r in rows] == list(range(1,N+1)), "Unexpected display order")
            return rows
        base = ordered("每例汇总",5)
        fcn = ordered("FCN预测",5+T)
        u = np.array([r[3] for r in base],dtype=np.float64)
        scores = np.array([r[2] for r in base],dtype=np.float64)
        x = np.array([r[4:] for r in fcn],dtype=np.float64)
        require(x.shape == (N,T) and np.isin(x,[0,1]).all(), "Invalid FCN matrix")
        require(np.all((u > 0) & (u < 1)), "Invalid clinical priors")
        require(np.array_equal(scores, [r[2] for r in fcn]), "HATCH rows misaligned")
        return torch.tensor(x,dtype=torch.float32), torch.tensor(u,dtype=torch.float32), scores
    finally:
        wb.close()


@torch.no_grad()
def replay(policy, x, u):
    return sampling_history(x, policy.bias, u, F.softplus(policy.raw), policy.gamma, True,
                            strategy="personalized", threshold=policy.threshold)


@torch.no_grad()
def check_anonymous_slots(policy, x, u, scores, result):
    # Test ALL within-point permutations of the coefficients. Match only
    # fixed score and prior, never a target decision. Discard all temporary codes.
    static = policy.w_prior.tolist()
    target = prior_logits(u.double().numpy())
    verified = 0
    for first, last in itertools.product(itertools.permutations(static[:3]),
                                         itertools.permutations(static[3:])):
        w = first + last
        z = BITS @ np.array(w) + policy.prior_bias.item()
        ok = (scores[:,None] == SCORES[None,:]) & (np.abs(target[:,None]-z[None,:]) < 1e-4)
        require((ok.sum(axis=1)==1).all(), "No unique anonymous code for this ordering")
        c = torch.tensor(BITS[ok.argmax(axis=1)],dtype=torch.float32)
        model = Policy().eval()
        model.load_state_dict(policy.state_dict(),strict=True)
        model.w_prior.copy_(torch.tensor(w,dtype=torch.float32))
        require(torch.allclose(torch.sigmoid(model.prior_bias+c @ model.w_prior),u,
                               atol=2e-7,rtol=0), "Incompatible prior")
        require(torch.equal(model.hard(x,c)[0],result), "Five-slot check failed")
        verified += 1
    return verified


def independent_stream(x, u, bias, weights, gamma, threshold):
    # Score before accessing the selected subset of the current hour.
    num, den, count, gap = np.zeros((4, len(u)),dtype=np.float64)
    m = np.zeros_like(x,dtype=bool)
    for t in range(x.shape[1]):
        hist = np.divide(num,den,out=np.zeros_like(num),where=den>0)
        smooth = (u + count*hist)/(1+count)
        z = bias + weights[0]*smooth + weights[1]*gap/T
        chosen = np.ones(len(u),dtype=bool) if t==0 else 1/(1+np.exp(-z)) >= threshold
        m[:,t] = chosen
        num *= gamma
        den *= gamma
        num[chosen] += x[chosen,t]
        den[chosen] += 1
        count[chosen] += 1
        gap += 1
        gap[chosen] = 1
    return m


@torch.no_grad()
def load_replay(checkpoint=DEFAULT_WEIGHTS):
    """Load only the schedule replay. Paired training files use a different loader."""
    meta = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(isinstance(meta, dict) and meta.get("purpose") == PURPOSE
            and "model" not in meta, "Expected a Fig. 9 post-hoc replay file")
    require(meta["repository_commit"] == REV, "Incompatible source revision")
    model = Policy().eval()
    model.load_state_dict(meta["policy"],strict=True)
    require(model.gamma == meta["gamma"] == .02 and model.threshold == meta["threshold"] == .5,
            "Configuration drift")
    require(model.alpha == meta["alpha"] == 1.0, "Prior strength mismatch")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "Nonfinite parameters")
    summary = json.loads((ROOT / "analysis/results/fig9_workbook.json").read_text(encoding="utf-8"))
    require(meta["workbook_sha256"] == summary["source_sha256"], "Source workbook mismatch")
    return model, meta


@torch.no_grad()
def verify(workbook, checkpoint=DEFAULT_WEIGHTS):
    model, meta = load_replay(checkpoint)
    x, u, scores = inputs(workbook)
    result, probabilities, histories, gaps = replay(model,x,u)
    decisions = result.bool()
    require(decisions[:,0].all() and torch.equal(decisions,probabilities >= .5), "Threshold check failed")
    altered = replay(model,torch.where(decisions,x,1-x),u)
    require(torch.equal(altered[0],result) and torch.equal(altered[1],probabilities),
            "Skipped inputs altered the schedule")
    effective = F.softplus(model.raw).tolist()
    online = independent_stream(x.numpy(),u.double().numpy(),model.bias.item(),
                                effective,model.gamma,model.threshold)
    m = result.numpy().astype(np.int64)
    require(np.array_equal(online,m), "Independent streaming check failed")
    number = check_anonymous_slots(model,x,u,scores,result)

    # Only now read evaluation targets. No per-row evaluation records are saved.
    sheet = hourly(workbook)
    folder = ROOT
    with (folder/"personalized_sampling"/"fig9a_masks.csv").open(
            encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    require([int(r["display_row"]) for r in rows]==list(range(1,N+1)), "Unexpected mask order")
    published = np.array([[int(b) for b in r["selected_72"]] for r in rows])
    archived = json.loads((folder/"analysis/results/fig9_workbook.json").read_text(encoding="utf-8"))
    require(published.shape == (N,T) and np.array_equal(sheet[:,:,4],published),
            "Workbook mask and repository mask differ")
    require(np.array_equal(x.numpy(),sheet[:,:,3]) and np.all(sheet[:,:,11] == scores[:,None])
            and np.allclose(u.numpy()[:,None],sheet[:,:,12],atol=2e-7,rtol=0), "Input mismatch")
    require(digest(workbook) == meta["workbook_sha256"] == archived["source_sha256"],
            "Workbook differs from the recorded source")
    y = sheet[:,:,2].astype(np.int64)
    n = m.sum(axis=1)
    miss = (y.sum(axis=1)>0) & ((m*y).sum(axis=1)==0)
    start = transitions(y,m,1)
    stop = transitions(y,m,-1)
    report = {
        "purpose": PURPOSE, "commit": REV, "trained_checkpoint": False,
        "clinical_feature_order_identified": False,
        "fit_basis": "Recorded per-hour logits, smoothed history, gap, HATCH totals and priors",
        "replay_inputs": ["worksheet fixed prior","FCN observations at selected hours"],
        "weights_effective": {"bias":round(model.bias.item(),6), "history":effective[0],
                              "gap_over_72":effective[1], "prior_bias":model.prior_bias.item(),
                              "anonymous_one_point_slots":model.w_prior.tolist()[:3],
                              "anonymous_two_point_slots":model.w_prior.tolist()[3:]},
        "threshold":model.threshold, "gamma":model.gamma, "max_logit_fit_residual":meta["max_logit_fit_residual"],
        "decision_count":int(m.size), "matched_decisions":int((m==published).sum()),
        "mismatches":int((m!=published).sum()), "matched_rows":int((m==published).all(1).sum()),
        "max_abs_probability_error":float(np.max(np.abs(probabilities.numpy()-sheet[:,:,7]))),
        "max_abs_smoothed_error":float(np.max(np.abs(histories.numpy()-sheet[:,:,9]))),
        "max_abs_gap_error":float(np.max(np.abs(gaps.numpy()-sheet[:,:,10]))),
        "independent_online_match":True, "skipped_input_flip_unchanged":True,
        "equivalent_anonymous_assignments_checked":number,
        "selected":int(n.sum()), "measurements_mean":round(float(n.mean()),2),
        "measurements_sd":round(float(n.std(ddof=1)),2),
        "reduction_pct":round(float(100*(1-m.mean())),2),
        "ecg_positive":int(y.sum()), "captured":int((m*y).sum()),
        "captured_pct":round(float(100*(m*y).sum()/y.sum()),1),
        "missed_cases":int(miss.sum()),
        "nsr_to_af":start, "af_to_nsr":stop
    }
    for k in ("selected","measurements_mean","measurements_sd","reduction_pct","ecg_positive",
              "captured","captured_pct","missed_cases","nsr_to_af","af_to_nsr"):
        require(report[k]==archived[k], f"Figure statistic mismatch in {k}")
    require(report["mismatches"]==0 and report["max_abs_probability_error"]<1e-6
            and report["max_abs_smoothed_error"]<1e-6 and report["max_abs_gap_error"]==0,
            "Mismatch with the recorded trajectory")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "verify"])
    parser.add_argument("--workbook", type=Path, required=True, help="Local source workbook")
    parser.add_argument("--weights", type=Path, help="New output for fit or alternate replay file for verify")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.mode == "fit":
        if args.weights is None or args.weights.resolve().is_relative_to(ROOT):
            parser.error("Give --weights a new path outside the repository")
        payload = fit(args.workbook)
        with args.weights.open("xb") as f:
            torch.save(payload, f)
        print("Saved post-hoc replay parameters. Run verify with the same --weights path.")
    else:
        report = verify(args.workbook, args.weights or DEFAULT_WEIGHTS)
        print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
