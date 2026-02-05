import base64
import sys
import os

def file_to_base64(filepath):
    if not os.path.exists(filepath):
        print(f"Error: File '{filepath}' not found.")
        return

    with open(filepath, "rb") as f:
        encoded_string = base64.b64encode(f.read()).decode("utf-8")
    
    output_file = "audio_base64.txt"
    with open(output_file, "w") as f:
        f.write(encoded_string)
    
    print(f"Success! Base64 string saved to '{output_file}'")
    print("Open that file, press Ctrl+A to select all, and copy it.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python get_base64.py <audio_file>")
    else:
        file_to_base64(sys.argv[1])
