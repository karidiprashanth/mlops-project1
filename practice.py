def find_duplicates(nums:list[int]):
    seen = set()
    duplicates = []
    for num in nums:
        if num in seen and num not in duplicates:
            duplicates.append(num)
        else:
            seen.add(num)
    return duplicates
print(find_duplicates([1,1,2,3,5,6,8,2]))
    