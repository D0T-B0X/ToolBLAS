r"""
Generate test cases for a given size and store them in a given file
To use:
python gen_nums.py --size=<size> --file=<filename>
"""

from random import uniform
import argparse
import struct

def store_test_cases(test_cases, filename):
    with open(f'{filename}.bin', "wb") as f:
        data = struct.pack(f"<{len(test_cases)}f", *test_cases)
        f.write(data)

def gen_test_cases(size):
    test_cases = []
    for _ in range(0, size):
        test_cases.append(uniform(-1.0, 1.0))
    return test_cases

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--size', type=int, help='Number of test cases to generate')
    parser.add_argument('--file', type=str, help='Name of the output file')

    args = parser.parse_args()
    test_cases = gen_test_cases(args.size)
    store_test_cases(test_cases, args.file)

if __name__ == "__main__":
    main()