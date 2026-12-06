{
  description = "Reproducible standalone Fortran analytic SDF, CSG, and raymarching core with flat C ABI";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.05";

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      makePackage = { stdenv, gfortran, fortran-fpm, lib }:
        stdenv.mkDerivation {
          pname = "sdf-core";
          version = "0.1.0";
          src = lib.cleanSourceWith {
            src = ./.;
            name = "sdf-core-source";
            filter = path: type:
              let base = baseNameOf (toString path);
              in !(builtins.elem base [ ".git" "build" ]);
          };
          strictDeps = true;
          nativeBuildInputs = [ gfortran fortran-fpm ];
          dontConfigure = true;
          buildPhase = ''
            runHook preBuild
            export PATH="${fortran-fpm}/bin:$PATH"
            fortran-fpm build --profile release
            runHook postBuild
          '';
          doCheck = true;
          checkPhase = ''
            runHook preCheck
            export PATH="${fortran-fpm}/bin:$PATH"
            fortran-fpm test --profile release
            runHook postCheck
          '';
          installPhase = ''
            runHook preInstall
            install -Dm644 include/sdf_core.h $out/include/sdf_core.h
            install -Dm644 include/ps2_sdf.h $out/include/ps2_sdf.h
            install -Dm644 "$(find build -name libsdf_core.a -type f | head -1)" $out/lib/libsdf_core.a
            runHook postInstall
          '';
          passthru = {
            license = "AGPL-3.0-only";
            cAbi = "flat C ABI; no derived-type ABI leakage";
          };
        };
      packageFor = system:
        let pkgs = nixpkgs.legacyPackages.${system}; in
        makePackage {
          stdenv = pkgs.stdenv;
          gfortran = pkgs.gfortran;
          fortran-fpm = pkgs.fortran-fpm;
          lib = pkgs.lib;
        };
    in {
      packages = nixpkgs.lib.genAttrs systems (system: {
        default = packageFor system;
      });
      devShells = nixpkgs.lib.genAttrs systems (system:
        let pkgs = nixpkgs.legacyPackages.${system}; in {
          default = pkgs.mkShell {
            packages = [ pkgs.gfortran pkgs.fortran-fpm ];
          };
        });
    };
}
