# Photo-to-mesh workflow on macOS

Use Apple RealityKit Object Capture to reconstruct a textured OBJ from overlapping
photos. This runs on the Mac's GPU. It needs the Swift command-line tools and no
third-party Swift packages. Hardware support was verified on the development Mac;
reconstruction quality and duration still need to be checked on the actual photos.

## Capture

- Start with 60–100 sharp photos of the wall, spanning low, middle, and high views.
  This is a starting capture budget, not a reconstruction requirement.
- Keep at least 70 percent overlap between neighbouring images. Include diagonal
  views into the cavity to capture its inner faces and backing.
- Use consistent lighting and the same camera lens. Keep the scene stationary.
- Photograph one insulation piece separately, without moving or compressing it.
- Measure cavity width, height, and depth, plus insulation dimensions. Keep one
  measured reference in the images so we can verify scale.
- Transfer original images to separate wall and insulation folders. Keep their
  metadata. A ZIP or AirDrop preserves quality better than sending chat previews.

## Reconstruct

From the repository root:

```bash
mkdir -p .build
swiftc -parse-as-library -O tools/reconstruct.swift -o .build/reconstruct
.build/reconstruct --check
.build/reconstruct /path/to/wall-photos /path/to/wall-preview preview
.build/reconstruct /path/to/wall-photos /path/to/wall-full full
.build/reconstruct /path/to/block-photos /path/to/block-full full --mask
```

Every output folder must be new. Preview lets us check alignment and coverage
before spending time on the full reconstruction. Full detail generates a denser
mesh and larger textures; it cannot recover surfaces absent from the input.
Masking is off for the wall to retain the surrounding scene, and optional for an
isolated insulation piece. The command logs progress and skipped input images.

## Use in simulation

Check orientation, cavity openings, scale, and missing surfaces against the photos
and measurements. Crop background and simplify excessive geometry as needed.
Use the mesh for appearance and measured individual beams for collision geometry.
Keep insulation a separate movable body and configure its physical properties.
A reconstruction does not measure friction, stiffness, or compression behaviour.

References: [Apple capture guidance](https://developer.apple.com/documentation/realitykit/capturing-photographs-for-realitykit-object-capture),
[Object Capture API](https://developer.apple.com/documentation/realitykit/creating-3d-objects-from-photographs),
[detail levels](https://developer.apple.com/documentation/realitykit/photogrammetrysession/request/detail).
