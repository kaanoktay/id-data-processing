import json
import zipfile
import os
import shutil
from pathlib import Path


def get_data_folders(dir_path):
    """
    Automatically detect all folders that contain input data (have input.json and input.zip).
    Excludes system folders like .venv.

    Args:
        dir_path (str): Path to the directory to search for data folders
    Returns:
        list: List of folder names that contain input data
    """
    data_dir = Path(dir_path)
    data_folders = []
    
    # Get all directories in current folder
    for item in data_dir.iterdir():
        if item.is_dir() and not item.name.startswith('.'):  # Skip hidden folders like .venv
            # Check if this folder contains necessary input data
            input_json = item / 'input.json'
            input_zip = item / 'input.zip'
            
            if input_json.exists() and input_zip.exists():
                data_folders.append(item)
            elif input_json.exists() or input_zip.exists():
                # If one doesn't exist, remove the folder
                print(f"Removing incomplete folder {item.name} (missing required files)")
                try:
                    shutil.rmtree(item)
                except Exception as e:
                    print(f"Error removing folder {item.name}: {e}")
    
    data_folders = sorted(data_folders)

    print(f"Found {len(data_folders)} valid data folders")

    return data_folders


def flatten_input_directory(input_dir):
    """
    Recursively finds files and checks for images. If no images are found, the parent
    folder is deleted. Otherwise, files are moved, renamed, and subdirectories are cleaned up.
    Returns True if the folder was kept, False if it was deleted.
    
    Args:
        input_dir (str): Path to the input directory
    """
    input_path = Path(input_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.gif', '.heic', '.heics', '.avif', '.avifs',
                        '.heif', '.bmp', '.tiff', '.webp', '.svg'}
    caption_extensions = ['.txt', '.text', '.json']
    image_count = 0
    caption_count = 0
    files_to_move = []
    subdirectories = []

    # Step 1: Walk the directory to gather all necessary information first.
    for root, _, files in os.walk(input_path):
        current_path = Path(root)
        
        if current_path != input_path:
            subdirectories.append(current_path)

        for file in files:
            file_path = current_path / file
            
            if file_path.suffix.lower() in image_extensions:
                image_count += 1
            elif file_path.suffix.lower() in caption_extensions:
                caption_count += 1
            
            if current_path != input_path:
                files_to_move.append(file_path)

    # Step 2: Decide whether to delete the entire parent folder.
    if image_count <= 1:
        parent_folder = input_path.parent
        if image_count == 0:
            print(f"  No image files found in {input_dir}, removing parent folder {parent_folder}")
        else:
            print(f"  Only {image_count} image file found in {input_dir}, removing parent folder {parent_folder}")
        try:
            shutil.rmtree(parent_folder)
            print(f"  Successfully removed {parent_folder}")
        except Exception as e:
            print(f"  Error removing {parent_folder}: {e}")
        return False # Indicate that the folder was deleted

    # Step 3: If images were found, proceed with moving files, renaming, and cleaning up.
    print(f"  Found {image_count} images and {caption_count} captions in {input_dir}.")

    if files_to_move:
        print(f"  Found {len(files_to_move)} files buried in subdirectories, moving to surface")
        moved_count = 0
        for file_path in files_to_move:
            try:
                target_path = input_path / file_path.name
                counter = 1
                while target_path.exists():
                    name, ext = os.path.splitext(file_path.name)
                    target_path = input_path / f"{name}_{counter}{ext}"
                    counter += 1
                
                shutil.move(str(file_path), str(target_path))
                moved_count += 1
            except Exception as e:
                print(f"    Warning: Failed to move {file_path.name}: {e}")
        
        if moved_count > 0:
            print(f"  Successfully moved {moved_count} files")
    else:
        print("  No buried files found, directory structure is already flat")

    # Step 4: Rename image and caption files and remove orphan captions.
    print("  Processing image and caption files...")
    
    all_files_in_input = list(input_path.iterdir())
    
    images = sorted([f for f in all_files_in_input if f.is_file() and f.suffix.lower() in image_extensions])
    captions = {f.stem: f for f in all_files_in_input if f.is_file() and f.suffix.lower() in caption_extensions}
    
    # Step 5: Remove orphan caption files that don't have a corresponding image
    orphan_captions = [caption for caption in captions.values() if caption.stem not in {img.stem for img in images}]
    if orphan_captions:
        for orphan in orphan_captions:
            orphan.unlink()
        
        print(f"  Removed {len(orphan_captions)} orphan caption files.")

    # Remove orphan captions from the captions dictionary so they don't get processed during renaming
    captions = {stem: path for stem, path in captions.items() if path.stem in {img.stem for img in images}}


    # Step 6: Now rename the remaining valid files
    print("  Renaming files to consistent format...")
    rename_count = 0
    
    # Add temporary prefix to all files to prevent conflicts
    temp_files = []
    for file_path in images + list(captions.values()):
        try:
            temp_path = file_path.with_name(f"TEMP_{file_path.name}")
            file_path.rename(temp_path)
            temp_files.append({'original': file_path, 'temp': temp_path})
        except Exception as e:
            print(f"    Warning: Failed to add temp prefix to {file_path.name}: {e}")
    
    # Rename from temp to final names
    temp_images = [f for f in temp_files if f['original'].suffix.lower() in image_extensions]
    temp_captions = {f['original'].stem: f['temp'] for f in temp_files if f['original'].suffix.lower() in caption_extensions}
    
    for i, img_info in enumerate(temp_images):
        temp_img_path = img_info['temp']
        original_img_path = img_info['original']
        original_stem = original_img_path.stem
        
        # Rename image from temp to final name
        new_img_path = temp_img_path.with_name(f"{i}{original_img_path.suffix}")
        try:
            temp_img_path.rename(new_img_path)
            rename_count += 1
        except Exception as e: 
            print(f"    Warning: Failed to rename image {temp_img_path.name}: {e}")
            continue

        # Check for and rename corresponding caption
        if original_stem in temp_captions:
            temp_caption_path = temp_captions[original_stem]
            # Keep the original caption extension, not the image extension
            new_caption_path = temp_caption_path.with_name(f"{i}{temp_caption_path.suffix}")
            try:
                temp_caption_path.rename(new_caption_path)
                rename_count += 1
            except Exception as e:
                print(f"    Warning: Failed to rename caption {temp_caption_path.name}: {e}")

    if rename_count > 0:
        print(f"  Successfully renamed {rename_count} files.")
    
    # Step 7: Clean up all subdirectories now that files are moved.
    if subdirectories:
        print("  Deleting all subdirectories...")
        # Sort by path length (deepest first) to avoid deleting a parent before its children
        subdirectories.sort(key=lambda p: len(str(p)), reverse=True)
        for dir_path in subdirectories:
            try:
                shutil.rmtree(dir_path)
            except FileNotFoundError:
                # This can happen if a parent directory was already removed
                pass
            except Exception as e:
                print(f"    Error deleting directory {dir_path}: {e}")
    
    return True # Indicate that the folder was kept


def sanitize_filename(filename, max_length=100):
    """Truncates a single filename component to a safe length."""
    
    name, ext = os.path.splitext(filename)
    
    # Reserve space for extension and an ellipsis
    max_name_length = max_length - len(ext)
    
    if max_name_length > 0:
        return name[:max_name_length] + ext
    else:
        return name + ext


def safe_extract_zip(zip_path, extract_to):
    """
    Safely extract a zip file, handling long filenames by truncating them.
    Directory names are left as-is.

    Args:
        zip_path (str): Path to the zip file
        extract_to (str): Directory to extract to
    """
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        for zip_info in zip_ref.infolist():
            # Skip directories
            if zip_info.is_dir():
                # Still create the directory in case it's empty
                target_path = Path(extract_to) / zip_info.filename
                target_path.mkdir(parents=True, exist_ok=True)
                continue

            # Split the path to isolate the filename
            parts = zip_info.filename.split('/')
            dir_path = "/".join(parts[:-1])
            original_filename = parts[-1]

            # Sanitize only the filename part
            sanitized_filename = sanitize_filename(original_filename)

            # Reconstruct the final path
            if dir_path:
                target_path = Path(extract_to) / dir_path / sanitized_filename
            else:
                target_path = Path(extract_to) / sanitized_filename

            # Ensure parent directory exists and extract
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # Extract the file
            with zip_ref.open(zip_info) as source:
                with open(target_path, 'wb') as target:
                    shutil.copyfileobj(source, target)


def unzip_and_flatten(data_folder, remove_zip=False):
    """
    Unzip the input.zip file and flatten the directory structure.
    Returns True if the folder was kept, False if it was deleted.
    
    Args:
        data_folder (Path): Full path to the data folder
        remove_zip (bool): Whether to remove the zip file after extraction
    """
    print(f"  Unzipping and flattening {data_folder.name}...")
    
    # Remove the input directory if it exists, then create it fresh
    input_dir = data_folder / "input"
    if os.path.exists(input_dir):
        shutil.rmtree(input_dir)
    os.makedirs(input_dir, exist_ok=True)

    # Use safe zip extraction instead of the default extractall
    try:
        safe_extract_zip(str(data_folder / "input.zip"), str(input_dir))
    except Exception as e:
        print(f"    Error during zip extraction: {e}")
        
        # Check if it's a bad zip file error
        if "Bad zip file" in str(e) or "Bad magic number" in str(e) or "zipfile.BadZipFile" in str(e):
            print(f"    Bad zip file detected for {data_folder.name}, removing entire folder...")
        else:
            print(f"    Extraction failed for {data_folder.name}, removing entire folder...")
        
        # Remove the entire data folder (this will also remove the zip file)
        if os.path.exists(data_folder):
            shutil.rmtree(data_folder)
        return False  # Indicate folder was deleted

    # Flatten the directory structure and get the status
    was_kept = flatten_input_directory(str(input_dir))

    # Optionally remove the zip file after extraction, only if the folder was kept
    if was_kept and remove_zip:
        os.remove(data_folder / "input.zip")
        print(f"  Removed {data_folder}/input.zip")
        
    return was_kept


def extract_inputs(dataset_input_dir, dataset_output_dir, remove_zip=True):
    """
    Main function to process all input folders.
    Automatically detects data folders, processes them, and moves them to storage.
    """
    print("Detecting data folders...")
    data_folders = get_data_folders(dataset_input_dir)
    
    # Create storage directories
    id_storage_dir = dataset_output_dir / "id"
    id_storage_dir.mkdir(exist_ok=True, parents=True)
    style_storage_dir = dataset_output_dir / "style"
    style_storage_dir.mkdir(exist_ok=True, parents=True)
    
    id_count = 0
    style_count = 0
    
    for data_folder in data_folders:
        print(f"\nProcessing {data_folder}...")
        
        # Use the unzip_and_flatten function and check if the folder was kept
        if unzip_and_flatten(data_folder, remove_zip):
            # Read JSON to determine if it's a style folder
            try:
                json_path = data_folder / "input.json"
                with open(json_path, "r") as f:
                    config = json.load(f)
                
                # Check if is_style is true and move accordingly
                if config.get("is_style") == True:
                    # Move to style storage
                    target_path = style_storage_dir / data_folder.name
                    if data_folder.exists():
                        shutil.move(str(data_folder), str(target_path))
                        print(f"  Moved {data_folder.name} to {dataset_output_dir}/style")
                        style_count += 1
                else:
                    # Move to ID storage
                    target_path = id_storage_dir / data_folder.name
                    if data_folder.exists():
                        shutil.move(str(data_folder), str(target_path))
                        print(f"  Moved {data_folder.name} to {dataset_output_dir}/id")
                        id_count += 1
                        
            except Exception as e:
                print(f"  Error reading JSON or moving {data_folder.name}: {e}")
                print(f"  Deleting {data_folder.name} due to error.")
                if data_folder.exists():
                    shutil.rmtree(str(data_folder))
                print(f"  Successfully deleted {data_folder.name}")
    
    print(f"\nProcessing complete! Moved {id_count} folders to {dataset_output_dir}/id and {style_count} folders to {dataset_output_dir}/style")


if __name__ == "__main__":
    dataset_input_dir = Path("/storage/dataset_input")
    dataset_output_dir = Path("/storage/dataset_output")
    extract_inputs(dataset_input_dir, dataset_output_dir)