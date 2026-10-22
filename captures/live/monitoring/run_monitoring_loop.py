
import subprocess
import sys
import time
from pathlib import Path

cycle_script = Path(__file__).with_name("run_monitoring_cycle.py")
pause_seconds = 30

print("Continuous monitoring started.")
print("Press Ctrl+C to stop.")

try:
    while True:
        started = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n[{started}] Starting monitoring cycle...", flush=True)

        result = subprocess.run(
            [sys.executable, str(cycle_script)],
            cwd=cycle_script.parents[3],
        )

        finished = time.strftime("%Y-%m-%d %H:%M:%S")
        if result.returncode == 0:
            print(f"[{finished}] Cycle completed.", flush=True)
        else:
            print(
                f"[{finished}] Cycle failed with exit code "
                f"{result.returncode}. Retrying after pause.",
                flush=True,
            )

        print(f"Waiting {pause_seconds} seconds...", flush=True)
        time.sleep(pause_seconds)

except KeyboardInterrupt:
    print("\nContinuous monitoring stopped by user.")
