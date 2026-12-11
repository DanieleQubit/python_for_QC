"""
What is a hash function, and how does it work?

A hash function takes any value and turns it into a number (the "hash").
Three rules:
  1. Same input  -> always the same hash (while the program runs).
  2. Different inputs -> (almost always) different hashes.
  3. It's fast to compute, no matter how big the collection is.

Sets and dicts use the hash to decide WHERE to store an item,
so later they can jump straight to it instead of searching.
"""

# ---------------------------------------------------------------------------
# 1. Python's built-in hash()
# ---------------------------------------------------------------------------
print("1) Python's built-in hash()")
print("   hash(42)       =", hash(42))        # small ints hash to themselves
print("   hash('apple')  =", hash("apple"))
print("   hash('apple')  =", hash("apple"), " <- same input, same hash")
print("   hash('apples') =", hash("apples"), " <- one letter more, totally different")
print("   hash((1, 2))   =", hash((1, 2)))     # tuples work (they can't change)

try:
    hash([1, 2])                            # lists can change, so no hash
except TypeError as e:
    print("   hash([1, 2])   -> TypeError:", e)
print("   (Note: string hashes change each time you run Python, for security.)")


# ---------------------------------------------------------------------------
# 2. Make our own simple hash function
# ---------------------------------------------------------------------------
def simple_hash(text, size):
    """Add up the character codes, then wrap the total into 0..size-1."""
    total = 0
    for char in text:
        total += ord(char)        # ord('a') = 97, ord('b') = 98, ...
    return total % size           # % keeps the number inside the table


print("\n2) Our own simple hash function (table with 10 slots)")
for word in ["cat", "dog", "bird", "fish"]:
    codes = " + ".join(str(ord(c)) for c in word)
    print(f"   {word:<5} -> {codes} = {sum(map(ord, word))} -> % 10 = {simple_hash(word, 10)}")


# ---------------------------------------------------------------------------
# 3. Use the hash to build a tiny hash table (how sets/dicts work inside)
# ---------------------------------------------------------------------------
class TinyHashTable:
    def __init__(self, size=10):
        self.size = size
        self.slots = [[] for _ in range(size)]   # each slot is a small "bucket"

    def add(self, word):
        index = simple_hash(word, self.size)     # the hash tells us the slot
        if word not in self.slots[index]:
            self.slots[index].append(word)

    def contains(self, word):
        index = simple_hash(word, self.size)     # jump straight to one slot...
        return word in self.slots[index]         # ...and only check that bucket

    def show(self):
        for i, bucket in enumerate(self.slots):
            print(f"   slot {i}: {bucket}")


print("\n3) A tiny hash table")
table = TinyHashTable(size=10)
for word in ["cat", "dog", "bird", "fish", "act"]:
    table.add(word)
table.show()

print("\n   Is 'dog' there? ", table.contains("dog"),
      f"(checked only slot {simple_hash('dog', 10)})")
print("   Is 'cow' there? ", table.contains("cow"),
      f"(checked only slot {simple_hash('cow', 10)})")


# ---------------------------------------------------------------------------
# 4. Collisions: two different inputs, same slot
# ---------------------------------------------------------------------------
print("\n4) Collisions")
print(f"   'cat' -> slot {simple_hash('cat', 10)},  'act' -> slot {simple_hash('act', 10)}")
print("   Same letters = same sum = same slot. That's a collision.")
print("   The table handles it by keeping both in the same bucket.")
print("   Our hash is weak (it ignores letter order). Python's real hash()")
print("   mixes the letters much better, so collisions are rare and")
print("   buckets stay tiny. That's why 'x in set' is O(1) on average.")
