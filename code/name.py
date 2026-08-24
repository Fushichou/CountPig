import os

folder_path = r"C:\Users\Fushichou_B\Downloads\กล้องทางเข้า"

for filename in os.listdir(folder_path):
    old_path = os.path.join(folder_path, filename)
    if os.path.isfile(old_path):
        name, ext = os.path.splitext(filename)
        if name.endswith("_train"):
            continue
        new_name = f"{name}_train{ext}"
        new_path = os.path.join(folder_path, new_name)

        os.rename(old_path, new_path)
        print(f"{filename} -> {new_name}")

print("เปลี่ยนชื่อไฟล์เรียบร้อย")