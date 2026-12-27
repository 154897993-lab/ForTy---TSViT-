"""Add epoch-boundary handoff to Fold 5 CACstar before it starts."""

from launch_g4 import archive, checked, ssh, sources


def replace_once(text, original, updated):
    if text.count(original) != 1:
        raise ValueError(f"Unexpected training source near {original!r}")
    return text.replace(original, updated)


def portable_sources():
    original = sources(5)["train_g4.py"]
    source = original.decode()
    source = replace_once(source, 'if best_epoch == len(history):', '''torch.set_rng_state(saved["torch_rng_state"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng_state"].cpu(), device=args.device)
        if best_epoch == len(history):''')
    source = replace_once(source, 'config=config, model=model.state_dict(), optimizer=opt.state_dict())', '''config=config, model=model.state_dict(), optimizer=opt.state_dict(),
                     torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state(args.device))''')
    source = replace_once(source, 'if epoch - best_epoch >= args.patience:\n            break', '''if epoch - best_epoch >= args.patience:
            break
        if epoch < args.epochs and (args.output / "pause_after_epoch").exists():
            atomic_json({"epoch": epoch, "last_sha256": sha(last), "best_sha256": sha(best)},
                        args.output / "handoff_ready.json")
            print(f"G4_HANDOFF_READY {args.group} epoch={epoch}", flush=True)
            raise SystemExit(42)''')
    wrapper = '''import os
import sys
from pathlib import Path

group = sys.argv[sys.argv.index("--group") + 1]
script = "train_g4_portable.py" if group == "CACstar" else "train_g4_original.py"
os.execv(sys.executable, [sys.executable, str(Path(__file__).with_name(script)), *sys.argv[1:]])
'''
    return {"train_g4_original.py": original, "train_g4_portable.py": source.encode(), "train_g4_dispatch.py": wrapper.encode()}


if __name__ == "__main__":
    files = portable_sources()
    command = '''cd ~/pastis-g4-folds2-5-20261215-fold5 &&
test ! -s CACstar/last.pt && ! grep -q 'G4_START CACstar' run.log &&
umask 077 && tar xzf - &&
cmp -s train_g4.py train_g4_original.py &&
python3 -m py_compile train_g4_portable.py train_g4_dispatch.py &&
mv train_g4_dispatch.py train_g4.py &&
echo FOLD5_CACSTAR_HANDOFF_PREPARED'''
    print(checked(ssh(3, command, archive(files)), "prepare Fold 5 epoch-boundary checkpoint").decode())
