import os
import shutil
from pathlib import Path


def get_all_folders(dir_path):
    """
    Automatically detect all folders in the given directory.
    Excludes system folders like .venv.

    Args:
        dir_path (str): Path to the directory to search for folders
    Returns:
        list: List of folder paths
    """
    data_dir = Path(dir_path)
    folders = []
    
    # Get all directories in current folder
    for item in data_dir.iterdir():
        if item.is_dir() and not item.name.startswith('.'):  # Skip hidden folders like .venv
            folders.append(item)
    
    folders = sorted(folders)
    print(f"Found {len(folders)} folders in {dir_path}")
    return folders


def process_folder(folder_path):
    """
    Process a single folder by:
    1. Moving all files from 'input' subdirectory to the main folder
    2. Deleting the 'input' subdirectory
    3. Deleting all text files in the main folder
    
    Args:
        folder_path (Path): Path to the folder to process
    """
    print(f"Processing folder: {folder_path.name}")
    
    # Check if 'input' subdirectory exists
    input_dir = folder_path / "input"
    if not input_dir.exists():
        print(f"  No 'input' subdirectory found in {folder_path.name}")
        return
    
    # Step 1: Move all files from 'input' to main folder
    print(f"  Moving files from 'input' to main folder...")
    moved_count = 0
    
    for file_path in input_dir.rglob('*'):
        if file_path.is_file():
            try:
                target_path = folder_path / file_path.name
                shutil.move(str(file_path), str(target_path))
                moved_count += 1
            except Exception as e:
                print(f"    Warning: Failed to move {file_path.name}: {e}")
    
    print(f"  Successfully moved {moved_count} files")
    
    # Step 2: Delete the 'input' subdirectory
    try:
        shutil.rmtree(input_dir)
        print(f"  Deleted 'input' subdirectory")
    except Exception as e:
        print(f"    Error deleting 'input' subdirectory: {e}")
    
    # Step 3: Delete .txt and .text files separately from .json files
    # Delete .txt and .text files first
    txt_text_extensions = ['.txt', '.text']
    txt_text_files = []
    
    for ext in txt_text_extensions:
        txt_text_files.extend(folder_path.glob(f"*{ext}"))
    
    if txt_text_files:
        deleted_count = 0
        for file_to_delete in txt_text_files:
            try:
                file_to_delete.unlink()
                deleted_count += 1
            except Exception as e:
                print(f"    Warning: Failed to delete {file_to_delete.name}: {e}")
        
        print(f"  Deleted {deleted_count} text files ({', '.join(txt_text_extensions)})")
    else:
        print(f"  No .txt or .text files found to delete")
    
    # Delete .json files separately
    json_files = list(folder_path.glob("*.json"))
    if json_files:
        deleted_count = 0
        for json_file in json_files:
            try:
                json_file.unlink()
                deleted_count += 1
            except Exception as e:
                print(f"    Warning: Failed to delete {json_file.name}: {e}")
        
        print(f"  Deleted {deleted_count} JSON files")
    else:
        print(f"  No JSON files found to delete")


def process_directory(main_directory):
    """
    Main function to process all folders in the given directory.
    
    Args:
        main_directory (str): Path to the main directory containing folders to process
    """
    print(f"Starting directory processing in: {main_directory}")
    
    # Get all folders
    folders = get_all_folders(main_directory)
    
    if not folders:
        print("No folders found to process.")
        return
    
    # Process each folder
    processed_count = 0
    for folder in folders:
        try:
            process_folder(folder)
            processed_count += 1
            print(f"  Completed processing {folder.name}")
        except Exception as e:
            print(f"  Error processing {folder.name}: {e}")
    
    print(f"Processing complete! Processed {processed_count} folders")


if __name__ == "__main__":
    # You can change this path to your target directory
    target_directory = "/storage/dataset_output/style"
    
    # Check if directory exists
    if not os.path.exists(target_directory):
        print(f"Directory {target_directory} does not exist!")
        print("Please update the target_directory variable in the script.")
    else:
        process_directory(target_directory)
