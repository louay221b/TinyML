"""First hardware smoke test. Not a performance evaluation."""
import argparse
import json
import math
import time
import serial


def exchange(conn, command, prefix, timeout=3.0):
    conn.write((command + "\n").encode("ascii"))
    conn.flush()
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        line = conn.readline().decode("ascii", errors="replace").strip()
        if line.startswith("ERR "):
            raise RuntimeError(f"{command}: {line}")
        if line == prefix or line.startswith(prefix + " "):
            return line
        # Ignore ROM/bootloader log lines.
    raise TimeoutError(f"No {prefix} reply to {command}")


def require(condition, description):
    if not condition:
        raise RuntimeError(description)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default="COM3")
    args = parser.parse_args()
    conn = serial.Serial(baudrate=115200, timeout=0.25, write_timeout=2)
    conn.dtr = False
    conn.rts = False
    conn.port = args.port
    with conn:
        time.sleep(1.5)
        conn.reset_input_buffer()
        for attempt in range(5):
            try:
                exchange(conn, "PING", "READY")
                break
            except TimeoutError:
                if attempt == 4:
                    raise
        info = exchange(conn, "INFO", "INFO")
        checks = []
        for mode in range(6):
            exchange(conn, f"M {mode}", "OK")
            actions = []
            for cmd in ("3 1 25 7 8", "3 0 25 7 8", "3 0 26 7 8"):
                answer = exchange(conn, cmd, "D").split()
                require(len(answer) == 5, f"Malformed D response: {answer}")
                actions.append(int(answer[1]))
            require(actions == [1, 0, 2], f"Mode {mode}: actions {actions}")
            summary = list(map(int, exchange(conn, "S", "SUMMARY").split()[1:]))
            require(len(summary) == 13, f"Malformed summary: {summary}")
            require(summary[:9] == [3, 2, 1, 0, 0, 2, 0, 0, 0],
                    f"Mode {mode}: unexpected counts {summary[:9]}")
            checks.append({"mode": mode, "actions": actions, "counts": summary[:9]})
        answer = exchange(conn, "F 100 8 8 0.1 0 -0.1 3", "F").split()
        require(len(answer) == 4 and int(answer[1]) == 100, f"Invalid F: {answer}")
        score = float(answer[2])
        require(math.isclose(score, 0.368097663, rel_tol=0, abs_tol=1e-6),
                f"Inference differs from frozen host reference: {score}")
        elapsed = int(answer[3])
        require(elapsed > 0, "Batch timer did not advance")
        exchange(conn, "M 4", "OK")
        print(json.dumps({"status": "PASS", "info": info, "modes": checks,
                          "state_bytes": summary[9], "free_heap_bytes": summary[10],
                          "min_free_heap_bytes_since_boot": summary[11],
                          "configured_cpu_mhz": summary[12],
                          "inference_score": score,
                          "single_smoke_batch_us": elapsed,
                          "repetitions": 100}, indent=2))


if __name__ == "__main__":
    main()
