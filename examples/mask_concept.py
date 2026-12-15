"""Inspect one masking decision with two summaries per measurement."""
import torch

from coval import ConceptMap, remove_concepts


def main() -> None:
    names = ("Heart rate", "Creatinine", "Lactate")
    mapping = ConceptMap(
        summary_to_concept=torch.tensor([0, 0, 1, 1, 2, 2]),
        trajectory_to_concept=torch.tensor([0, 1, 2]),
        missing_summary=torch.zeros(6),
        num_concepts=3,
    )
    # Each pair of summary columns contains the mean and maximum.
    # Values are synthetic. Lactate was absent before masking.
    recorded = {
        "summary": torch.tensor([[0.4, 0.6, 1.2, 1.4, 0.0, 0.0]]),
        "clock": torch.tensor([[[0.2, 1.0, 0.0], [0.4, 1.2, 0.0], [0.6, 1.4, 0.0]]]),
        "observed": torch.tensor([[1.0, 1.0, 0.0]]),
    }
    drop = torch.tensor([[False, True, False]])
    reduced = remove_concepts(recorded, drop, mapping)
    for name, view in (("Recorded", recorded), ("Reduced", reduced)):
        print(f"{name:<14} {'mean':>5} {'max':>5}   trajectory       available")
        for j, label in enumerate(names):
            mean, peak = view["summary"][0, 2 * j : 2 * j + 2].tolist()
            path = " ".join(f"{v:.1f}" for v in view["clock"][0, :, j].tolist())
            flag = int(view["observed"][0, j])
            print(f"{label:<14} {mean:5.1f} {peak:5.1f}   {path}      {flag}")
        print()

    # Only a newly hidden measurement can supply a reconstruction target.
    removed = recorded["observed"].bool() & drop
    print("Reconstruction target:", ", ".join(n for n, m in zip(names, removed[0]) if m))


if __name__ == "__main__":
    main()
