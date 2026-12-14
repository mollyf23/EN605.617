### Intro to GPU Programming
### Molly Fawcett

My final project is located in the finalproject folder. It uses a CUDA pipeline to generate terrain and outputs to a OpenGL VBO to be rendered in real time in an interactive window. There are variable sliders on a GUI to edit the values that define the terrain: 

- alpha: max height of the terrain 
- beta: controls roughness/smoothness of the terrain 
- erostion iterations: number of times to run thermal erosion step. 0 turns erosion off. 
- talus angle: the steepest slope that material can rest on before falling down/erosion
- erosion rate: how much excess material moves per iteration

the camera is also movable by holding down the mouse button on any part of the screen. the camera will move towards the point of your mouse at a set velocity. to reset the camera, use 'I' on the keyboard.

To generate a new random seed for vertices, use 'S' on the keyboard. 

There is also a headless mode that can be run to output the height maps to a PGM file using a --pgm flag.

Usage:
terrain.exe [N] [beta] [seed] [amplitude] [output] 
//   N          grid size, power of 2         (default 512)
//   beta       spectral exponent             (default 2.2)
//   seed       cuRAND seed                   (default 1234)
//   amplitude  max height                    (default 50.0)
//   output     PGM path                      (default terrain.pgm)
//  --pgm      run headless (no OpenGL window)
//  --shared   use shared memory in erosion kernel (default false)

the assignment_config.yaml is configured to run the program multiple times in PGM mode where it just outputs terrain to a pgm file, and then run once more to open the GUI for user interaction.