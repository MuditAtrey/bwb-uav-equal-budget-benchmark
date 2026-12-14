"""Write an OpenFOAM (v2606) incompressible RANS case, k-omega SST, half model, for a design prepared by rans_geom.py.
usage: python3 rans_case.py GEOMDIR CASEDIR ALPHA_DEG [SURF_LEVEL=6] [NPROC=6] [NITER=1500] [BACKGROUND_H=0.25]
The freestream is rotated by alpha (geometry fixed), matching the SU2 Euler cases. Forces use the half reference area,
the reference chord and the moment centre of the lattice evaluation, so coefficients are directly comparable."""
import sys, os, json, math, shutil

geom, case, alpha = sys.argv[1], sys.argv[2], float(sys.argv[3])
lev = int(sys.argv[4]) if len(sys.argv) > 4 else 6
npr = int(sys.argv[5]) if len(sys.argv) > 5 else 6
niter = int(sys.argv[6]) if len(sys.argv) > 6 else 1500
r = json.load(open(os.path.join(geom, "ref.json")))
V, a = r["V"], math.radians(alpha)
nu = 1.516e-5          # air at 95.5 kPa, 284.9 K (the SU2 freestream): mu 1.773e-5 Pa s, rho 1.168 kg/m3
k_inf = 1.5 * (0.001 * V) ** 2          # 0.1 % turbulence intensity
om_inf = k_inf / (nu * 1.0)              # eddy-viscosity ratio 1
for d in ("0.orig", "constant/triSurface", "system"): os.makedirs(os.path.join(case, d), exist_ok=True)
shutil.copy(os.path.join(geom, "wing.stl"), os.path.join(case, "constant/triSurface/wing.stl"))

H = lambda cls, obj, loc="": f"""FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {cls};\n    {('location \"' + loc + '\";') if loc else ''}\n    object {obj};\n}}\n"""
def w(path, text): open(os.path.join(case, path), "w").write(text)

# ---------------- mesh: background block, half domain y >= 0 -----------------
X0, X1, Y1, Z0, Z1 = -5.0, 12.0, 5.0, -5.0, 5.0
h = float(sys.argv[7]) if len(sys.argv) > 7 else 0.25   # background cell size; surface cells are h / 2**level
nx, ny, nz = round((X1 - X0) / h), round(Y1 / h), round((Z1 - Z0) / h)
w("system/blockMeshDict", H("dictionary", "blockMeshDict") + f"""
convertToMeters 1;
vertices ( ({X0} 0 {Z0}) ({X1} 0 {Z0}) ({X1} {Y1} {Z0}) ({X0} {Y1} {Z0}) ({X0} 0 {Z1}) ({X1} 0 {Z1}) ({X1} {Y1} {Z1}) ({X0} {Y1} {Z1}) );
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
boundary (
  symmetry {{ type symmetryPlane; faces ( (0 1 5 4) ); }}
  farfield {{ type patch; faces ( (0 4 7 3) (1 2 6 5) (3 7 6 2) (0 3 2 1) (4 5 6 7) ); }}
);
""")
w("system/surfaceFeatureExtractDict", H("dictionary", "surfaceFeatureExtractDict") + """
wing.stl { extractionMethod extractFromSurface; includedAngle 150; subsetFeatures { nonManifoldEdges no; openEdges yes; } writeObj no; }
""")
bb = r["bbox"]
w("system/snappyHexMeshDict", H("dictionary", "snappyHexMeshDict") + f"""
castellatedMesh true; snap true; addLayers true;
geometry {{
  wing.stl {{ type triSurfaceMesh; name wing; }}
  near {{ type searchableBox; min ({bb[0]-0.25} 0 {bb[2]-0.2}); max ({bb[3]+0.4} {bb[4]+0.25} {bb[5]+0.2}); }}
  wake {{ type searchableBox; min ({bb[0]+0.2} 0 {bb[2]-0.12}); max ({bb[3]+1.5} {bb[4]+0.1} {bb[5]+0.15}); }}
}};
castellatedMeshControls {{
  maxLocalCells 3000000; maxGlobalCells 9000000; minRefinementCells 10; maxLoadUnbalance 0.10; nCellsBetweenLevels 3;
  features ( {{ file "wing.eMesh"; level {lev + 1}; }} );
  refinementSurfaces {{ wing {{ level ({lev} {lev + 1}); patchInfo {{ type wall; }} }} }}
  resolveFeatureAngle 25;
  refinementRegions {{ near {{ mode inside; levels ((1E15 {lev - 3})); }} wake {{ mode inside; levels ((1E15 {lev - 3})); }} }}
  locationInMesh ({X1 - 1.0} {Y1 - 1.0} {Z1 - 1.0}); allowFreeStandingZoneFaces true;
}}
snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 100; nRelaxIter 5; nFeatureSnapIter 10; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap false; }}
addLayersControls {{
  relativeSizes false;
  layers {{ wing {{ nSurfaceLayers 4; }} }}
  firstLayerThickness 0.0003; expansionRatio 1.25; minThickness 0.00005;
  nGrow 0; featureAngle 180; slipFeatureAngle 30; nRelaxIter 5; nRelaxedIter 20; nSmoothSurfaceNormals 1; nSmoothNormals 3; nSmoothThickness 10;
  maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.6; minMedialAxisAngle 90; nBufferCellsNoExtrude 0; nLayerIter 50;
}}
meshQualityControls {{
  maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-15; minTetQuality 1e-15; minArea -1;
  minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.05; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
  relaxed {{ maxNonOrtho 75; }}
}}
mergeTolerance 1e-6;
""")

# ---------------- physics ----------------
U = (V * math.cos(a), 0.0, V * math.sin(a))
w("constant/transportProperties", H("dictionary", "transportProperties") + f"transportModel Newtonian;\nnu {nu};\n")
w("constant/momentumTransport", H("dictionary", "momentumTransport") + "simulationType RAS;\nRAS { model kOmegaSST; turbulence on; printCoeffs on; }\n")
w("constant/turbulenceProperties", H("dictionary", "turbulenceProperties") + "simulationType RAS;\nRAS { RASModel kOmegaSST; model kOmegaSST; turbulence on; printCoeffs on; }\n")
Us = f"({U[0]:.6f} {U[1]:.6f} {U[2]:.6f})"
w("0.orig/U", H("volVectorField", "U") + f"dimensions [0 1 -1 0 0 0 0];\ninternalField uniform {Us};\nboundaryField {{\n  #includeEtc \"caseDicts/setConstraintTypes\"\n  farfield {{ type freestreamVelocity; freestreamValue uniform {Us}; }}\n  symmetry {{ type symmetryPlane; }}\n  wing {{ type noSlip; }}\n}}\n")
w("0.orig/p", H("volScalarField", "p") + "dimensions [0 2 -2 0 0 0 0];\ninternalField uniform 0;\nboundaryField {\n  #includeEtc \"caseDicts/setConstraintTypes\"\n  farfield { type freestreamPressure; freestreamValue uniform 0; }\n  symmetry { type symmetryPlane; }\n  wing { type zeroGradient; }\n}\n")
w("0.orig/k", H("volScalarField", "k") + f"dimensions [0 2 -2 0 0 0 0];\ninternalField uniform {k_inf:.6g};\nboundaryField {{\n  #includeEtc \"caseDicts/setConstraintTypes\"\n  farfield {{ type inletOutlet; inletValue uniform {k_inf:.6g}; value uniform {k_inf:.6g}; }}\n  symmetry {{ type symmetryPlane; }}\n  wing {{ type kqRWallFunction; value uniform {k_inf:.6g}; }}\n}}\n")
w("0.orig/omega", H("volScalarField", "omega") + f"dimensions [0 0 -1 0 0 0 0];\ninternalField uniform {om_inf:.6g};\nboundaryField {{\n  #includeEtc \"caseDicts/setConstraintTypes\"\n  farfield {{ type inletOutlet; inletValue uniform {om_inf:.6g}; value uniform {om_inf:.6g}; }}\n  symmetry {{ type symmetryPlane; }}\n  wing {{ type omegaWallFunction; value uniform {om_inf:.6g}; }}\n}}\n")
w("0.orig/nut", H("volScalarField", "nut") + "dimensions [0 2 -1 0 0 0 0];\ninternalField uniform 0;\nboundaryField {\n  #includeEtc \"caseDicts/setConstraintTypes\"\n  farfield { type calculated; value uniform 0; }\n  symmetry { type symmetryPlane; }\n  wing { type nutUSpaldingWallFunction; value uniform 0; }\n}\n")

w("system/controlDict", H("dictionary", "controlDict") + f"""
application simpleFoam; startFrom latestTime; startTime 0; stopAt endTime; endTime {niter}; deltaT 1;
writeControl timeStep; writeInterval {niter}; purgeWrite 1; writeFormat binary; writePrecision 8; writeCompression off; timeFormat general; runTimeModifiable true;
functions {{
  forceCoeffs1 {{
    type forceCoeffs; libs (forces); writeControl timeStep; writeInterval 1; log false;
    patches (wing); rho rhoInf; rhoInf 1; p p; U U;
    CofR ({r["xref"]:.6f} 0 0); liftDir ({-math.sin(a):.8f} 0 {math.cos(a):.8f}); dragDir ({math.cos(a):.8f} 0 {math.sin(a):.8f}); pitchAxis (0 1 0);
    magUInf {V:.6f}; lRef {r["cref"]:.6f}; Aref {r["sref_half"]:.6f};
  }}
  yPlus1 {{ type yPlus; libs (fieldFunctionObjects); writeControl writeTime; }}
}}
""")
w("system/fvSchemes", H("dictionary", "fvSchemes") + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; grad(U) cellLimited Gauss linear 1; grad(k) cellLimited Gauss linear 1; grad(omega) cellLimited Gauss linear 1; }
divSchemes { default none; div(phi,U) bounded Gauss linearUpwind grad(U); div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind;
  div((nuEff*dev2(T(grad(U))))) Gauss linear; }
laplacianSchemes { default Gauss linear limited 0.5; }
interpolationSchemes { default linear; }
snGradSchemes { default limited 0.5; }
wallDist { method meshWave; }
""")
w("system/fvSolution", H("dictionary", "fvSolution") + """
solvers {
  p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.05; }
  Phi { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
  "(U|k|omega)" { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.1; }
}
SIMPLE { nNonOrthogonalCorrectors 1; consistent yes; residualControl { p 1e-7; U 1e-8; "(k|omega)" 1e-8; } }
potentialFlow { nNonOrthogonalCorrectors 3; }
relaxationFactors { equations { U 0.7; ".*" 0.6; } fields { p 1; } }
""")
w("system/decomposeParDict", H("dictionary", "decomposeParDict") + f"numberOfSubdomains {npr};\nmethod scotch;\n")
w("system/meshQualityDict", H("dictionary", "meshQualityDict") + "#includeEtc \"caseDicts/mesh/generation/meshQualityDict\"\n")
print(f"case {case}: alpha {alpha} deg, U {Us}, surface level {lev} ({h / 2 ** lev * 1000:.2f} mm), {npr} procs, {niter} iterations")
