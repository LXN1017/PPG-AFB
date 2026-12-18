"""Audit the later five-fold refit against the saved personalized outputs.

This is a separate refit, not the checkpoint set for the reported study.
No participant-level inputs or outputs are written by this script.
"""
import argparse
import hashlib
from io import BytesIO
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE), str(BASE.parent)]
from burden_architecture import Burden, Policy, cfg
from release_io import aligned, binary72, fraction, predictions

# These checksums pin the five exported refit files, not the study predictions.
SHA256 = {
    1: "1f0278faed2685e46eb190adad899e20c5f6f5db143db48aff115c2c4b7d23e2",
    2: "0956ad08452f9b01bd9b4e23a771dc459a648822946ac092b25004f865bb3eb1",
    3: "be28114502e967d842fdb50a3ccdd22dd0db4ae573c0be58449ab684d79fd37a",
    4: "f7e81fcf652a114e60246f2042e20a72a91581ef1eb75563e763902976a8c800",
    5: "0922c9ca580816a1ba50a60572f193bd73418dfe234fd62fe68e1f7082296a1d",
}


def _load(fold):
    payload = (HERE / f"fold_{fold}.pt").read_bytes()
    if hashlib.sha256(payload).hexdigest() != SHA256[fold]:
        raise ValueError(f"Checksum mismatch in refit fold {fold}.")
    state = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
    if set(state) != {"model", "policy", "fold", "gamma", "lam"}:
        raise ValueError("Unexpected checkpoint fields.")
    if state["fold"] != fold or state["gamma"] != 0.95 or state["lam"] != 0.03:
        raise ValueError(f"Unexpected training settings in refit fold {fold}.")
    model = Burden()
    policy = Policy(state["gamma"])
    for name, module in (("model", model), ("policy", policy)):
        source = state[name]
        expected = module.state_dict()
        if source.keys() != expected.keys():
            raise ValueError(f"Unexpected {name} keys in refit fold {fold}.")
        for key, target in expected.items():
            value = source[key]
            if (type(value) is not torch.Tensor or value.shape != target.shape
                    or value.dtype != target.dtype or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid {name} tensor in refit fold {fold}.")
        module.load_state_dict(source, strict=True)
    return model.eval(), policy.eval()


def _outside_repository(path):
    if path.resolve().is_relative_to(BASE.parent.resolve()):
        raise ValueError("Keep private evaluation inputs outside the repository.")
    if not path.is_file():
        raise ValueError("An external input file could not be found.")
    return path


def _hatch(text):
    try:
        score = float(text)
    except (ValueError, TypeError):
        raise ValueError("HATCH must be an integer in [0, 7].") from None
    if not score.is_integer() or not 0 <= score <= 7:
        raise ValueError("HATCH must be an integer in [0, 7].")
    return score


@torch.inference_mode()
def replay(inputs=None, references=None):
    dims = tuple(cfg[k] for k in ("d_model", "attention_heads", "encoder_layers", "feedforward_dim"))
    if dims != (128, 8, 6, 512):
        raise ValueError("The architecture does not match this refit.")
    models = {fold: _load(fold) for fold in range(1, 6)}
    print("Separate refit: all five weight files and model structures verified.")
    if inputs is None:
        print("No private inputs supplied. Prediction replay was not performed.")
        return

    public, folds, saved = predictions(
        BASE / "workbook_personalized.csv", "reported_prediction", "selected_72"
    )
    # Alignment requires a unique ID per participant, exact ID sets and equal fold IDs.
    rows = aligned(_outside_repository(inputs), public, "fold", "hatch", "snapshot_72")
    h = torch.tensor([_hatch(r["hatch"]) for r in rows], dtype=torch.float32)
    x = torch.tensor([list(map(int, binary72(r["snapshot_72"]))) for r in rows],
                     dtype=torch.long)
    target_mask = torch.tensor(
        [list(map(int, binary72(r["selected_72"]))) for r in public.values()],
        dtype=torch.bool,
    )
    if not target_mask[:, 0].all():
        raise ValueError("A public mask does not select the first hour.")

    mask = torch.zeros_like(target_mask)
    estimated = np.empty(len(rows), dtype=np.float64)
    for fold, (model, policy) in models.items():
        ix = np.flatnonzero(folds == fold)
        # The stored mask, prediction and any reference burden are excluded from inference.
        selected = policy.hard(x[ix], h[ix])[0]
        mask[ix] = selected.bool()
        estimated[ix] = model(x[ix], selected).numpy()
    if not np.isfinite(estimated).all():
        raise ValueError("A refit prediction is not finite.")
    different = mask != target_mask
    delta = estimated - saved
    print(f"Participants: {len(rows)}")
    print(f"Selected hours: refit {int(mask.sum())}, saved {int(target_mask.sum())}")
    print(f"Different mask positions: {int(different.sum())}/{mask.numel()}")
    print(f"Exactly matching 72-hour masks: {int((~different.any(dim=1)).sum())}/{len(rows)}")
    print(f"Mean signed difference (refit minus saved): {delta.mean():.8f}")
    print(f"Mean absolute difference from saved predictions: {np.abs(delta).mean():.8f}")
    print(f"Maximum absolute difference from saved predictions: {np.abs(delta).max():.8f}")
    print(f"Predictions matching within 0.000002: {int((np.abs(delta) <= 2e-6).sum())}/{len(rows)}")
    if references is not None:
        y = fraction(aligned(_outside_repository(references), public, "reference"), "reference")
        print(f"Refit MAE against supplied references: {np.abs(estimated - y).mean():.8f}")
        print(f"Saved-prediction MAE against supplied references: {np.abs(saved - y).mean():.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Private CSV with id,fold,hatch,snapshot_72")
    parser.add_argument("--references", type=Path, help="Optional private CSV with id,reference")
    args = parser.parse_args()
    if args.references is not None and args.inputs is None:
        parser.error("--references requires --inputs")
    torch.set_num_threads(2)
    try:
        replay(args.inputs, args.references)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        # Do not echo CSV values, participant identifiers or private paths on failure.
        if isinstance(exc, ValueError) and str(exc).startswith(
            ("Checksum mismatch", "HATCH must", "Keep private", "Unexpected", "Participant fold",
             "Input IDs", "Expected", "Invalid", "An external", "The architecture")
        ):
            parser.error(str(exc))
        parser.error("Replay failed. Check the CSV schema, fold assignments and weight files.")
