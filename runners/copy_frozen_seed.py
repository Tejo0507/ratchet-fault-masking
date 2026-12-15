import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1])
for k in map(int, sys.argv[2:]):
    for det in ("moment", "moment_norevin"):
        src = out / f"moment__{det}__frozen__seed0.csv"
        dst = out / f"moment__{det}__frozen__seed{k}.csv"
        df = pd.read_csv(src)
        df["seed"] = k
        df.to_csv(dst, index=False)
        print(f"{dst.name}: {len(df)} rows from seed0")
