import csv
from collections import Counter

with open(r'd:\Image Classification\product-10k\test.csv', 'r') as f:
    reader = csv.DictReader(f)
    rows = list(reader)

classes = [r['class'] for r in rows]
counter = Counter(classes)

print(f"Total rows in CSV: {len(rows)}")
print(f"Total unique classes: {len(counter)}")
print(f"\nTop 15 largest classes:")
for cls, cnt in counter.most_common(15):
    print(f"  Class {cls}: {cnt} images")

print(f"\nSmallest 15 classes:")
for cls, cnt in counter.most_common()[-15:]:
    print(f"  Class {cls}: {cnt} images")

# Distribution stats
counts = list(counter.values())
print(f"\nDistribution stats:")
print(f"  Min images per class: {min(counts)}")
print(f"  Max images per class: {max(counts)}")
print(f"  Mean images per class: {sum(counts)/len(counts):.1f}")
print(f"  Median: {sorted(counts)[len(counts)//2]}")
