// Fast version of prepare.py for billion-edge SNAP graphs (same output format).
// Usage: prepare_big input.txt.gz output.txt
//   reads the gzipped SNAP edge list through `pigz -dc` (or `zcat`), skips '#' lines and
//   self loops, renumbers vertices in order of first appearance, keeps each undirected
//   edge once (min, max), sorts and removes duplicates, and writes
//   "n m" + m lines "u v" to output.txt and "new old" lines to output.txt.ids.
// Build: g++ -O3 -fopenmp -o prepare_big prepare_big.cpp
#include <parallel/algorithm>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
using namespace std;

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: prepare_big input.txt.gz output.txt\n"); return 1; }
    string cmd = string("pigz -dc '") + argv[1] + "' 2>/dev/null || zcat '" + argv[1] + "'";
    FILE* in = popen(cmd.c_str(), "r");
    if (!in) { perror("popen"); return 1; }

    vector<int64_t> newid;              // old id -> new id, -1 = not seen yet
    vector<int64_t> oldid;              // new id -> old id
    vector<uint64_t> keys;              // (min << 32) | max
    keys.reserve(1900000000ULL);
    auto id = [&](int64_t x) {
        if (x >= (int64_t)newid.size()) newid.resize(max<int64_t>(x + 1, newid.size() * 3 / 2), -1);
        if (newid[x] < 0) { newid[x] = oldid.size(); oldid.push_back(x); }
        return newid[x];
    };

    // Parse "x y" lines from a large buffer; a line may cross a buffer boundary.
    vector<char> buf(1 << 26);
    size_t have = 0;
    bool comment = false;
    int64_t num[2]; int k = 0; int64_t cur = -1;
    while (true) {
        size_t got = fread(buf.data() + have, 1, buf.size() - have, in);
        size_t end = have + got;
        if (end == 0) break;
        for (size_t i = 0; i < end; i++) {
            char c = buf[i];
            if (comment) { if (c == '\n') comment = false; continue; }
            if (c == '#' && cur < 0 && k == 0) { comment = true; continue; }
            if (c >= '0' && c <= '9') { cur = (cur < 0 ? 0 : cur * 10) + (c - '0'); continue; }
            if (cur >= 0) { if (k < 2) num[k] = cur; k++; cur = -1; }
            if (c == '\n') {
                if (k >= 2 && num[0] != num[1]) {
                    uint64_t u = id(num[0]), v = id(num[1]);
                    keys.push_back(u < v ? (u << 32 | v) : (v << 32 | u));
                }
                k = 0;
            }
        }
        have = 0;
        if (got == 0) break;
    }
    if (cur >= 0 && k < 2) num[k++] = cur;
    if (k >= 2 && num[0] != num[1]) {
        uint64_t u = id(num[0]), v = id(num[1]);
        keys.push_back(u < v ? (u << 32 | v) : (v << 32 | u));
    }
    pclose(in);
    fprintf(stderr, "read %zu edges, %zu vertices\n", keys.size(), oldid.size());

    __gnu_parallel::sort(keys.begin(), keys.end());
    size_t m = unique(keys.begin(), keys.end()) - keys.begin();
    fprintf(stderr, "%zu edges after removing %zu duplicates\n", m, keys.size() - m);

    FILE* out = fopen(argv[2], "w");
    if (!out) { perror(argv[2]); return 1; }
    fprintf(out, "%zu %zu\n", oldid.size(), m);
    vector<char> ob(1 << 26);
    size_t pos = 0;
    for (size_t i = 0; i < m; i++) {
        if (pos > ob.size() - 32) { fwrite(ob.data(), 1, pos, out); pos = 0; }
        char* p = ob.data() + pos;
        p = to_chars(p, p + 12, keys[i] >> 32).ptr; *p++ = ' ';
        p = to_chars(p, p + 12, keys[i] & 0xffffffffULL).ptr; *p++ = '\n';
        pos = p - ob.data();
    }
    fwrite(ob.data(), 1, pos, out);
    fclose(out);

    FILE* ids = fopen((string(argv[2]) + ".ids").c_str(), "w");
    for (size_t i = 0; i < oldid.size(); i++) fprintf(ids, "%zu %lld\n", i, (long long)oldid[i]);
    fclose(ids);
    return 0;
}
