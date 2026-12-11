"""
Show that `item in collection` is O(n) for a list and O(1) on average for a set.

The idea: make the collection 10x bigger each time and time the same lookup.
- List: it scans element by element, so its time should grow about 10x each step.
- Set:  it uses a hash table, so its time should stay roughly flat.
"""

import timeit

SIZES = [1_000, 10_000, 100_000, 1_000_000]
REPEATS = 200  # lookups per measurement

print(f"{'n':>10} | {'list (µs)':>12} | {'set (µs)':>10} | {'list / set':>10}")
print("-" * 52)

for n in SIZES:
    x = [i for i in range(n)]   # list, as in your example
    y = set(x)                  # set built from the same values

    # Worst case for the list: a value that is NOT there,
    # so Python has to check every single element before answering False.
    target = -1

    t_list = timeit.timeit(lambda: target in x, number=REPEATS) / REPEATS
    t_set = timeit.timeit(lambda: target in y, number=REPEATS) / REPEATS

    print(f"{n:>10,} | {t_list * 1e6:>12.2f} | {t_set * 1e6:>10.3f} | {t_list / t_set:>9,.0f}x")


# ---------------------------------------------------------------------------
# Where the item sits matters for a list, but not for a set
# ---------------------------------------------------------------------------
n = 1_000_000
x = list(range(n))
y = set(x)

print(f"\nPosition of the item (n = {n:,}):")
for label, target in [("first", 0), ("middle", n // 2), ("last", n - 1), ("missing", -1)]:
    t_list = timeit.timeit(lambda: target in x, number=50) / 50
    t_set = timeit.timeit(lambda: target in y, number=50) / 50
    print(f"  {label:>7}: list {t_list * 1e6:>10.2f} µs   set {t_set * 1e6:.3f} µs")


# ---------------------------------------------------------------------------
# The practical optimisation: many lookups -> convert to a set once
# ---------------------------------------------------------------------------
data = list(range(100_000))
queries = list(range(0, 200_000, 20))  # 10,000 lookups, about half are misses


def lookup_with_list():
    return sum(1 for q in queries if q in data)


def lookup_with_set():
    s = set(data)  # building the set once costs O(n)...
    return sum(1 for q in queries if q in s)  # ...then each lookup is O(1)


assert lookup_with_list() == lookup_with_set()  # same answer either way

t1 = timeit.timeit(lookup_with_list, number=1)
t2 = timeit.timeit(lookup_with_set, number=1)
print(f"\n{len(queries):,} lookups in {len(data):,} items:")
print(f"  using the list:                       {t1:.3f} s")
print(f"  converting to a set first (included): {t2:.4f} s   (~{t1 / t2:,.0f}x faster)")

