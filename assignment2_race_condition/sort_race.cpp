// ARTI 503 - Assignment 2 - Group 9MS2G1
// Race conditions, synchronisation and scaling for our parallel sorting project.
//
// Build:  g++ -O2 -fopenmp sort_race.cpp -o sort_race
// Run:    ./sort_race            (default: 10M elements for race tests, 50M for sorting, 3 runs)
//         ./sort_race 20000000   (smaller sorting test if the PC has little RAM)
//
// Output: asks for your name, prints tables on screen and writes "results - <name>.csv"

#include <omp.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32)
  #ifndef NOMINMAX
  #define NOMINMAX
  #endif
  #include <windows.h>
#elif defined(__APPLE__)
  #include <sys/sysctl.h>
#else
  #include <unistd.h>
#endif
#if defined(__x86_64__) || defined(__i386__)
  #include <cpuid.h>
#endif

typedef uint32_t u32;
typedef uint64_t u64;

static int RUNS = 3;
static FILE *csv = nullptr;

struct Stat { double avg, mn, mx; int correct_runs; };

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------
static std::vector<u32> make_data(size_t n, unsigned seed) {
    std::vector<u32> a(n);
    std::mt19937 rng(seed);
    for (size_t i = 0; i < n; i++) a[i] = rng();
    return a;
}

static void report(const char *exp, const char *ver, int threads, const Stat &s,
                   double seq_time, const char *note) {
    double sp = seq_time / s.avg;
    const char *ok = (s.correct_runs == RUNS) ? "YES" : (s.correct_runs == 0 ? "NO" : "SOMETIMES");
    printf("  %-26s %3d thr  correct=%-9s (%d/%d)  avg=%8.4f s  min=%8.4f  max=%8.4f  speed-up=%6.2f  %s\n",
           ver, threads, ok, s.correct_runs, RUNS, s.avg, s.mn, s.mx, sp, note);
    fprintf(csv, "%s,%s,%d,%s,%d,%.6f,%.6f,%.6f,%.3f,%s\n", exp, ver, threads, ok,
            s.correct_runs, s.avg, s.mn, s.mx, sp, note);
    fflush(stdout);
    fflush(csv);
}

template <class F>
static Stat measure(F f) {  // f() returns true if the result is correct
    Stat s{0, 1e30, 0, 0};
    for (int r = 0; r < RUNS; r++) {
        double t0 = omp_get_wtime();
        bool ok = f();
        double t = omp_get_wtime() - t0;
        s.avg += t; s.mn = std::min(s.mn, t); s.mx = std::max(s.mx, t);
        if (ok) s.correct_runs++;
    }
    s.avg /= RUNS;
    return s;
}


// ---------------------------------------------------------------------------
// System information (CPU name, cores, RAM, OS) - printed and saved in results.csv
// ---------------------------------------------------------------------------
struct SysInfo { std::string cpu, os; int physical = 0, logical = 0; double ram_gb = 0; };

static std::string trim(std::string s) {
    size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

static SysInfo get_sysinfo() {
    SysInfo si;
    si.logical = omp_get_num_procs();
#if defined(__x86_64__) || defined(__i386__)
    unsigned int r[12] = {0};
    if (__get_cpuid_max(0x80000000, nullptr) >= 0x80000004) {
        __get_cpuid(0x80000002, &r[0], &r[1], &r[2], &r[3]);
        __get_cpuid(0x80000003, &r[4], &r[5], &r[6], &r[7]);
        __get_cpuid(0x80000004, &r[8], &r[9], &r[10], &r[11]);
        char name[49] = {0}; memcpy(name, r, 48); si.cpu = trim(name);
    }
#endif
#if defined(_WIN32)
    si.os = "Windows";
    DWORD len = 0;
    GetLogicalProcessorInformation(nullptr, &len);
    if (len) {
        std::vector<SYSTEM_LOGICAL_PROCESSOR_INFORMATION> buf(len / sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION));
        if (GetLogicalProcessorInformation(buf.data(), &len))
            for (auto &x : buf) if (x.Relationship == RelationProcessorCore) si.physical++;
    }
    MEMORYSTATUSEX ms; ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms)) si.ram_gb = ms.ullTotalPhys / 1073741824.0;
#elif defined(__APPLE__)
    si.os = "macOS";
    char name[256] = {0}; size_t n = sizeof name;
    if (si.cpu.empty() && sysctlbyname("machdep.cpu.brand_string", name, &n, nullptr, 0) == 0) si.cpu = trim(name);
    int v = 0; n = sizeof v;
    if (sysctlbyname("hw.physicalcpu", &v, &n, nullptr, 0) == 0) si.physical = v;
    int64_t mem = 0; n = sizeof mem;
    if (sysctlbyname("hw.memsize", &mem, &n, nullptr, 0) == 0) si.ram_gb = mem / 1073741824.0;
#else
    si.os = "Linux";
    long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);
    if (pages > 0 && psz > 0) si.ram_gb = (double)pages * psz / 1073741824.0;
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512]; int cores = 0;
        while (fgets(line, sizeof line, f)) {
            if (si.cpu.empty() && !strncmp(line, "model name", 10)) { char *c = strchr(line, ':'); if (c) si.cpu = trim(c + 1); }
            if (!cores && !strncmp(line, "cpu cores", 9)) { char *c = strchr(line, ':'); if (c) cores = atoi(c + 1); }
        }
        fclose(f); si.physical = cores;
    }
#endif
    if (si.cpu.empty()) si.cpu = "unknown";
    return si;
}

// ---------------------------------------------------------------------------
// Shared resource 1: the digit-count array (histogram) used by Radix Sort
// ---------------------------------------------------------------------------
static void exp_histogram(const std::vector<u32> &a, const std::vector<int> &threads) {
    const size_t n = a.size();
    long long ref[256] = {0};
    for (size_t i = 0; i < n; i++) ref[a[i] & 255]++;
    auto check = [&](const long long *c) {
        for (int d = 0; d < 256; d++) if (c[d] != ref[d]) return false;
        return true;
    };
    printf("\n=== Experiment 1: Radix Sort digit-count array count[256] (n = %zu) ===\n", n);

    long long c[256];
    Stat seq = measure([&] {
        memset(c, 0, sizeof c);
        for (size_t i = 0; i < n; i++) c[a[i] & 255]++;
        return check(c);
    });
    report("histogram", "sequential", 1, seq, seq.avg, "baseline");

    for (int t : threads) {
        omp_set_num_threads(t);
        long long lost = 0;
        Stat s = measure([&] {
            memset(c, 0, sizeof c);
            // RACE: count[d]++ is read-modify-write on a shared array, no protection
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++) c[a[i] & 255]++;   // <-- RACE CONDITION
            long long tot = 0; for (int d = 0; d < 256; d++) tot += c[d];
            lost = (long long)n - tot;
            return check(c);
        });
        char note[96]; snprintf(note, sizeof note, "lost updates in last run = %lld", lost);
        report("histogram", "race (no sync)", t, s, seq.avg, note);

        s = measure([&] {
            memset(c, 0, sizeof c);
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++) {
                #pragma omp critical
                c[a[i] & 255]++;
            }
            return check(c);
        });
        report("histogram", "critical", t, s, seq.avg, "");

        omp_lock_t lock; omp_init_lock(&lock);
        s = measure([&] {
            memset(c, 0, sizeof c);
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++) {
                omp_set_lock(&lock); c[a[i] & 255]++; omp_unset_lock(&lock);
            }
            return check(c);
        });
        omp_destroy_lock(&lock);
        report("histogram", "lock", t, s, seq.avg, "one omp_lock_t");

        s = measure([&] {
            memset(c, 0, sizeof c);
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++) {
                #pragma omp atomic
                c[a[i] & 255]++;
            }
            return check(c);
        });
        report("histogram", "atomic", t, s, seq.avg, "");

        s = measure([&] {
            memset(c, 0, sizeof c);
            #pragma omp parallel for reduction(+ : c[:256])
            for (long long i = 0; i < (long long)n; i++) c[a[i] & 255]++;
            return check(c);
        });
        report("histogram", "reduction", t, s, seq.avg, "array reduction");

        s = measure([&] {
            memset(c, 0, sizeof c);
            #pragma omp parallel
            {
                long long local[256] = {0};               // private copy per thread
                #pragma omp for nowait
                for (long long i = 0; i < (long long)n; i++) local[a[i] & 255]++;
                for (int d = 0; d < 256; d++) {
                    #pragma omp atomic
                    c[d] += local[d];                     // merge once per thread
                }
            }
            return check(c);
        });
        report("histogram", "private buffer", t, s, seq.avg, "local count + merge");
    }
}

// ---------------------------------------------------------------------------
// Shared resource 2: a checksum used to verify the sorted output
// ---------------------------------------------------------------------------
static void exp_checksum(const std::vector<u32> &a, const std::vector<int> &threads) {
    const size_t n = a.size();
    u64 ref = 0;
    for (size_t i = 0; i < n; i++) ref += a[i];
    printf("\n=== Experiment 2: checksum variable sum (n = %zu) ===\n", n);

    u64 sum;
    Stat seq = measure([&] {
        sum = 0;
        for (size_t i = 0; i < n; i++) sum += a[i];
        return sum == ref;
    });
    report("checksum", "sequential", 1, seq, seq.avg, "baseline");

    for (int t : threads) {
        omp_set_num_threads(t);
        long long diff = 0;
        Stat s = measure([&] {
            sum = 0;
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++) sum += a[i];        // <-- RACE CONDITION
            diff = (long long)(ref - sum);
            return sum == ref;
        });
        char note[96]; snprintf(note, sizeof note, "missing from sum in last run = %lld", diff);
        report("checksum", "race (no sync)", t, s, seq.avg, note);

        s = measure([&] {
            sum = 0;
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++) {
                #pragma omp critical
                sum += a[i];
            }
            return sum == ref;
        });
        report("checksum", "critical", t, s, seq.avg, "");

        s = measure([&] {
            sum = 0;
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++) {
                #pragma omp atomic
                sum += a[i];
            }
            return sum == ref;
        });
        report("checksum", "atomic", t, s, seq.avg, "");

        s = measure([&] {
            sum = 0;
            #pragma omp parallel for reduction(+ : sum)
            for (long long i = 0; i < (long long)n; i++) sum += a[i];
            return sum == ref;
        });
        report("checksum", "reduction", t, s, seq.avg, "");
    }
}

// ---------------------------------------------------------------------------
// Shared resource 3: the shared write index used when partitioning (Quick Sort)
// ---------------------------------------------------------------------------
static void exp_partition(const std::vector<u32> &a, const std::vector<int> &threads) {
    const size_t n = a.size();
    const u32 pivot = 0x80000000u;  // about half of the values are smaller
    size_t ref_k = 0; u64 ref_sum = 0;
    for (size_t i = 0; i < n; i++) if (a[i] < pivot) { ref_k++; ref_sum += a[i]; }
    std::vector<u32> out(n);
    auto check = [&](size_t k) {
        if (k != ref_k) return false;
        u64 s = 0; for (size_t i = 0; i < k; i++) s += out[i];
        return s == ref_sum;
    };
    printf("\n=== Experiment 3: shared output index k when copying values < pivot (n = %zu) ===\n", n);

    Stat seq = measure([&] {
        size_t k = 0;
        for (size_t i = 0; i < n; i++) if (a[i] < pivot) out[k++] = a[i];
        return check(k);
    });
    report("partition", "sequential", 1, seq, seq.avg, "baseline");

    for (int t : threads) {
        omp_set_num_threads(t);
        long long missing = 0;
        Stat s = measure([&] {
            size_t k = 0;
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++)
                if (a[i] < pivot) out[k++] = a[i];                           // <-- RACE CONDITION
            missing = (long long)ref_k - (long long)k;
            return check(k);
        });
        char note[96]; snprintf(note, sizeof note, "elements lost in last run = %lld", missing);
        report("partition", "race (no sync)", t, s, seq.avg, note);

        s = measure([&] {
            size_t k = 0;
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++)
                if (a[i] < pivot) {
                    #pragma omp critical
                    out[k++] = a[i];
                }
            return check(k);
        });
        report("partition", "critical", t, s, seq.avg, "");

        s = measure([&] {
            size_t k = 0;
            #pragma omp parallel for
            for (long long i = 0; i < (long long)n; i++)
                if (a[i] < pivot) {
                    size_t idx;
                    #pragma omp atomic capture
                    idx = k++;
                    out[idx] = a[i];
                }
            return check(k);
        });
        report("partition", "atomic capture", t, s, seq.avg, "");

        s = measure([&] {
            std::vector<size_t> cnt(t + 1, 0);
            #pragma omp parallel num_threads(t)
            {
                int id = omp_get_thread_num();
                size_t lo = n * id / t, hi = n * (id + 1) / t, c = 0;
                for (size_t i = lo; i < hi; i++) if (a[i] < pivot) c++;
                cnt[id + 1] = c;
                #pragma omp barrier
                #pragma omp single
                for (int j = 1; j <= t; j++) cnt[j] += cnt[j - 1];          // prefix sum
                size_t k = cnt[id];
                for (size_t i = lo; i < hi; i++) if (a[i] < pivot) out[k++] = a[i];
            }
            return check(cnt[t]);
        });
        report("partition", "private count+prefix", t, s, seq.avg, "two passes, no locks");
    }
}

// ---------------------------------------------------------------------------
// The project itself: sorting speed-up
// ---------------------------------------------------------------------------
static void radix_seq(std::vector<u32> &a, std::vector<u32> &buf) {
    size_t n = a.size();
    u32 *src = a.data(), *dst = buf.data();
    for (int shift = 0; shift < 32; shift += 8) {
        size_t cnt[256] = {0};
        for (size_t i = 0; i < n; i++) cnt[(src[i] >> shift) & 255]++;
        size_t pos = 0;
        for (int d = 0; d < 256; d++) { size_t c = cnt[d]; cnt[d] = pos; pos += c; }
        for (size_t i = 0; i < n; i++) dst[cnt[(src[i] >> shift) & 255]++] = src[i];
        std::swap(src, dst);
    }
}

static void radix_par(std::vector<u32> &a, std::vector<u32> &buf, int t) {
    size_t n = a.size();
    u32 *src = a.data(), *dst = buf.data();
    std::vector<size_t> cnt((size_t)t * 256);
    for (int shift = 0; shift < 32; shift += 8) {
        std::fill(cnt.begin(), cnt.end(), 0);
        #pragma omp parallel num_threads(t)
        {
            int id = omp_get_thread_num();
            size_t lo = n * id / t, hi = n * (id + 1) / t;
            size_t *my = &cnt[(size_t)id * 256];
            for (size_t i = lo; i < hi; i++) my[(src[i] >> shift) & 255]++;   // private histogram
            #pragma omp barrier
            #pragma omp single
            {
                size_t pos = 0;                                          // prefix sum: digit-major, thread-minor
                for (int d = 0; d < 256; d++)
                    for (int j = 0; j < t; j++) { size_t c = cnt[(size_t)j * 256 + d]; cnt[(size_t)j * 256 + d] = pos; pos += c; }
            }
            for (size_t i = lo; i < hi; i++) dst[my[(src[i] >> shift) & 255]++] = src[i];
        }
        std::swap(src, dst);
    }
}

static void msort_rec(u32 *a, u32 *buf, size_t n, size_t cutoff) {
    if (n <= cutoff) { std::sort(a, a + n); return; }
    size_t h = n / 2;
    #pragma omp task
    msort_rec(a, buf, h, cutoff);
    #pragma omp task
    msort_rec(a + h, buf + h, n - h, cutoff);
    #pragma omp taskwait
    std::merge(a, a + h, a + h, a + n, buf);
    std::copy(buf, buf + n, a);
}

static void exp_sorting(size_t n, const std::vector<int> &threads) {
    printf("\n=== Experiment 4: sorting %zu random integers (the project) ===\n", n);
    std::vector<u32> orig = make_data(n, 42), a(n), buf(n), ref = orig;
    std::sort(ref.begin(), ref.end());
    auto check = [&] { return a == ref; };

    Stat base = measure([&] { a = orig; double t0 = omp_get_wtime(); std::sort(a.begin(), a.end());
                              (void)t0; return check(); });
    // measure() includes the copy; time the copy alone and subtract it
    Stat cp = measure([&] { a = orig; return true; });
    auto fix = [&](Stat s) { s.avg -= cp.avg; s.mn -= cp.avg; s.mx -= cp.avg; return s; };
    base = fix(base);
    report("sorting", "std::sort", 1, base, base.avg, "reference baseline");

    Stat rs = fix(measure([&] { a = orig; radix_seq(a, buf); return check(); }));
    report("sorting", "radix sequential", 1, rs, base.avg, "");

    for (int t : threads) {
        omp_set_num_threads(t);
        Stat s = fix(measure([&] { a = orig; radix_par(a, buf, t); return check(); }));
        report("sorting", "radix parallel", t, s, base.avg, "private histograms");

        s = fix(measure([&] {
            a = orig;
            #pragma omp parallel num_threads(t)
            #pragma omp single
            msort_rec(a.data(), buf.data(), n, 100000);
            return check();
        }));
        report("sorting", "merge sort (tasks)", t, s, base.avg, "cutoff 100000");
    }
}

int main(int argc, char **argv) {
    size_t n_sort = 50000000, n_race = 10000000;
    if (argc > 1) n_sort = strtoull(argv[1], nullptr, 10);
    if (argc > 2) RUNS = atoi(argv[2]);

    int procs = omp_get_num_procs();
    std::vector<int> threads;
    for (int t : {1, 2, 4, 8, 16, 32}) if (t <= procs) threads.push_back(t);
    if (threads.back() != procs) threads.push_back(procs);

    // ask for the member's name so every results file has a different name
    char namebuf[128] = {0};
    printf("Enter your name in English (e.g. Mohammed AlKhalifah) and press Enter: ");
    fflush(stdout);
    if (!fgets(namebuf, sizeof namebuf, stdin)) namebuf[0] = 0;
    std::string member;
    for (char *p = namebuf; *p; p++) {
        char ch = *p;
        if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_') member += ch;
        else if (ch == ' ' && !member.empty() && member.back() != ' ') member += ' ';
    }
    member = trim(member);
    if (member.empty()) member = "unknown";
    std::string fname = "results - " + member + ".csv";

    SysInfo si = get_sysinfo();
    printf("ARTI 503 - Assignment 2 - Group 9MS2G1\n");
    printf("------------------------------------------------------------\n");
    printf("Member         : %s\n", member.c_str());
    printf("CPU            : %s\n", si.cpu.c_str());
    if (si.physical > 0) printf("Cores / threads: %d physical cores / %d logical processors\n", si.physical, si.logical);
    else                 printf("Cores / threads: ? physical cores / %d logical processors\n", si.logical);
    printf("RAM            : %.1f GB\n", si.ram_gb);
    printf("OS             : %s\n", si.os.c_str());
#ifdef __VERSION__
    printf("Compiler       : g++ %s\n", __VERSION__);
#endif
    printf("------------------------------------------------------------\n");
    printf("Runs per test: %d | data: %zu values (race tests), %zu values (sorting)\n", RUNS, n_race, n_sort);
    printf("Thread counts tested:");
    for (int t : threads) printf(" %d", t);
    printf("\n");

    csv = fopen(fname.c_str(), "w");
    if (!csv) { printf("Could not create %s\n", fname.c_str()); return 1; }
    fprintf(csv, "experiment,version,threads,correct,correct_runs,avg_s,min_s,max_s,speedup,note\n");
    fprintf(csv, "system,member,0,,,,,,,%s\n", member.c_str());
    fprintf(csv, "system,cpu,%d,,,,,,,\"%s\"\n", si.logical, si.cpu.c_str());
    fprintf(csv, "system,physical_cores,%d,,,,,,,\n", si.physical);
    fprintf(csv, "system,ram_gb,0,,,,,,,%.1f\n", si.ram_gb);
    fprintf(csv, "system,os,0,,,,,,,%s\n", si.os.c_str());
    fprintf(csv, "system,data_size,0,,,,,,,race=%zu sort=%zu runs=%d\n", n_race, n_sort, RUNS);

    std::vector<u32> data = make_data(n_race, 7);
    exp_histogram(data, threads);
    exp_checksum(data, threads);
    exp_partition(data, threads);
    exp_sorting(n_sort, threads);

    fclose(csv);
    printf("\nDone. Results saved to: %s\n", fname.c_str());
    return 0;
}
