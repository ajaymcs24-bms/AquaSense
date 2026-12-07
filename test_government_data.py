
from government_data import fetch_cgwb_groundwater
from government_data import compare_parameter_by_location

print("Downloading Karnataka CGWB data...")

result = fetch_cgwb_groundwater(
    state="Karnataka"
)

frame = result["data"]

print("\nSOURCE DETAILS")
print(result["source_metadata"])

print("\nDATASET SHAPE")
print(frame.shape)

print("\nAVAILABLE COLUMNS")
print(frame.columns.tolist())

print("\nFIRST FIVE RECORDS")
print(frame.head())

if "fluoride" in frame.columns:

    print("\nDISTRICT-WISE FLUORIDE SUMMARY")

    summary = compare_parameter_by_location(
        frame,
        "fluoride",
        location_level="district"
    )

    for row in summary[:10]:
        print(row)
