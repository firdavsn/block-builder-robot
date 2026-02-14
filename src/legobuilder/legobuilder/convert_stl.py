"""Convert ASCII STL files to binary format for RViz2 compatibility."""
import stl
import sys
import os

def main():
    if len(sys.argv) < 2:
        print("Usage: python convert_stl.py <file1.stl> [file2.stl ...]")
        sys.exit(1)

    for path in sys.argv[1:]:
        print(f"Converting {path} from ASCII to binary...")
        mesh = stl.mesh.Mesh.from_file(path)
        os.rename(path, path + ".ascii_bak")
        mesh.save(path)
        print(f"  Done: {os.path.getsize(path)} bytes")

if __name__ == "__main__":
    main()
