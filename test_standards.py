
from standards import (
    compare_value,
    compare_dataset_statistics,
    get_registry_metadata
)

print("AQUASENSE STANDARDS TEST")

print("\n1. pH")
print(compare_value("pH", 8.9, "pH"))

print("\n2. Fluoride")
print(compare_value("Fluoride", 1.8, "mg/L"))

print("\n3. Arsenic")
print(compare_value("Arsenic", 0.02, "mg/L"))

print("\n4. Nitrate")
print(compare_value("Nitrate", 60, "mg/L"))

print("\n5. Unknown parameter")
print(compare_value("UnknownChemical", 20, "mg/L"))

print("\n6. Unit mismatch")
print(compare_value("Fluoride", 2, "NTU"))

print("\n7. Registry information")
print(get_registry_metadata())
