# Assignment 2: race conditions and synchronisation (C++ / OpenMP)

In Assignments 1 and 2 our group worked on parallel sorting. `sort_race.cpp` runs four
experiments. The first three take one shared variable from our sorting code (the digit-count
array of Radix Sort, the checksum of the output, and the output index of the Quick Sort
partition). Each one runs without protection first, and then with critical, atomic,
reduction, an OpenMP lock or private copies, and every version checks its own result.
The fourth experiment sorts 50 million random integers with parallel Radix Sort and Merge Sort.
We use these results in Section 4.1 of our Stage 3 paper.

Build and run:

```bash
g++ -O2 -fopenmp sort_race.cpp -o sort_race
./sort_race
```

`results/` has one CSV file for each of the 11 members' computers.
The full Assignment 2 report was submitted on Blackboard.
