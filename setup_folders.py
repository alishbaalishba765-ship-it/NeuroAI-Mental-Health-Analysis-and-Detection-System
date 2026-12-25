import os

# Define the folder structure and files to create
structure = {
    "dataset/data": [],  # Empty folder for dataset parts (301_P, 302_P etc.)
    "src": [
        "__init__.py",
        "extract_text.py",
        "extract_audio.py",
        "extract_visual.py"
    ],
    ".": [
        "main.py",
        "requirements.txt"
    ]
}

def create_project_structure():
    print("🚀 NeuroShift Project Structure Create Ho Raha Hai...\n")
    
    for folder, files in structure.items():
        # 1. Create directory if it doesn't exist
        if folder != ".":
            os.makedirs(folder, exist_ok=True)
            print(f"📁 Folder Ban Gaya: {folder}")
            
        # 2. Create files inside that directory
        for file in files:
            file_path = file if folder == "." else os.path.join(folder, file)
            if not os.path.exists(file_path):
                with open(file_path, 'w') as f:
                    # Requirements file mein basic packages pehle se likh dete hain
                    if file == "requirements.txt":
                        f.write("pandas\nnumpy\nlibrosa\nscikit-learn\n")
                    else:
                        f.write("# NeuroShift Project File\n")
                print(f"📄 File Ban Gayi: {file_path}")
            else:
                print(f"⚠️ File Pehle Se Maujood Hai: {file_path}")

    print("\n✅ Poora Structure Successfully Ready Hai! Ab Aap Code Kar Sakti Hain.")

if __name__ == "__main__":
    create_project_structure()