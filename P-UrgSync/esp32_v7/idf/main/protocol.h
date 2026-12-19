#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include "core.h"

namespace purg {
// Platform provides a byte sink, the monotonic timer and diagnostic values.
// Shared with the desktop protocol test; no Arduino dependency.
template<class Platform>
class Protocol {
    Platform &platform;
    Engine engine{mode(4)};
    char line[256]{};
    size_t used = 0;
    bool overflow = false;
    volatile double bench_input[6]{};
    volatile float bench_sink = 0;

    void say(const char *fmt, ...) {
        char buf[512];
        va_list args;
        va_start(args, fmt);
        const int len = std::vsnprintf(buf, sizeof(buf), fmt, args);
        va_end(args);
        if (len > 0 && size_t(len) < sizeof(buf))
            platform.write(buf, size_t(len));
    }

    void handle(const char *s) {
        if (std::strcmp(s, "PING") == 0) {
            ready();
            return;
        }
        if (std::strcmp(s, "INFO") == 0) {
            say("INFO %s CPU_MHZ %u\n", platform.version(), platform.cpu_mhz());
            return;
        }
        if (std::strcmp(s, "S") == 0) {
            const auto &c = engine.c;
            say("SUMMARY %llu %llu %llu %llu %llu %llu %llu %llu %llu %u %u %u %u\n",
                (unsigned long long)c.rows, (unsigned long long)c.packets,
                (unsigned long long)c.violations, (unsigned long long)c.calls,
                (unsigned long long)c.opportunities, (unsigned long long)c.shadow,
                (unsigned long long)c.optional, (unsigned long long)c.optional_breaches,
                (unsigned long long)c.inference_breaches, (unsigned)sizeof(Engine),
                platform.free_heap(), platform.min_free_heap(), platform.cpu_mhz());
            return;
        }
        int id;
        char trailing;
        if (std::sscanf(s, "M %d %c", &id, &trailing) == 1 && id >= 0 && id <= 5) {
            engine = Engine(mode(id));
            say("OK\n");
            return;
        }
        if (s[0] == 'F' && s[1] == ' ') {
            double f[6];
            int reps;
            if (std::sscanf(s, "F %d %lf %lf %lf %lf %lf %lf %c", &reps,
                &f[0], &f[1], &f[2], &f[3], &f[4], &f[5], &trailing) != 7 ||
                reps < 1 || reps > 2000) {
                say("ERR F\n");
                return;
            }
            for (int i = 0; i < 6; ++i) {
                if (!isfinite(f[i])) { say("ERR F\n"); return; }
                bench_input[i] = f[i];
            }
            const float score = infer(f); // warm-up outside measurement
            const int64_t start = platform.now_us();
            for (int k = 0; k < reps; ++k) {
                double x[6];
                for (int j = 0; j < 6; ++j) x[j] = bench_input[j];
                bench_sink = infer(x);
            }
            const int64_t elapsed = platform.now_us() - start;
            say("F %d %.9g %lld\n", reps, (double)score, (long long)elapsed);
            return;
        }
        int n, g;
        double x[3];
        if (std::sscanf(s, "%d %d %lf %lf %lf %c", &n, &g, &x[0], &x[1], &x[2],
            &trailing) != 5 || n < 1 || n > 3 || (g != 0 && g != 1) ||
            (engine.started && engine.channels != n)) {
            say("ERR row\n");
            return;
        }
        for (int j = 0; j < n; ++j)
            if (!isfinite(x[j])) { say("ERR nonfinite\n"); return; }
        const int64_t start = platform.now_us();
        const auto d = engine.step(x, n, g != 0);
        const int64_t elapsed = platform.now_us() - start;
        say("D %d %d %.9g %lld\n", d.action, int(d.called),
            (double)d.score, (long long)elapsed);
    }
public:
    explicit Protocol(Platform &p) : platform(p) {}
    void ready() { say("READY\n"); }

    void feed(char ch) {
        if (ch == '\r') return;
        if (ch == '\n') {
            if (overflow) say("ERR long line\n");
            else {
                line[used] = 0;
                handle(line);
            }
            used = 0;
            overflow = false;
        } else if (!overflow) {
            if (ch == 0 || used + 1 >= sizeof(line)) overflow = true;
            else line[used++] = ch;
        }
    }
};
}
