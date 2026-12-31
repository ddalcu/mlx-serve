class MlxServe < Formula
  desc "Native LLM server for Apple Silicon with OpenAI & Anthropic compatible APIs"
  homepage "https://github.com/ddalcu/mlx-serve"
  version "26.12.6"
  sha256 "0fc4cddd1fdb2ec8735685be384a15e49909de6186fb05c8b172ffdd93635fdf"
  url "https://github.com/ddalcu/mlx-serve/releases/download/v#{version}/mlx-serve-bin-macos-arm64.tar.gz"

  depends_on macos: :sonoma
  depends_on arch: :arm64

  def install
    libexec.install Dir["lib/*"]
    bin.install "mlx-serve"

    # Apache-2.0 section 4 wants the license text and the NOTICE attributions to
    # reach whoever receives the binary, and the binary links Apache-2.0 Metal
    # kernels. Guarded so an older tarball still installs.
    %w[LICENSE LICENSE-APACHE-2.0 NOTICE SPLASH-LICENSE SPLASH-THIRD_PARTY_NOTICES].each do |f|
      doc.install f if File.exist?(f)
    end

    # Fix rpaths to use bundled libs in libexec (avoids conflicts with mlx/mlx-c)
    system "install_name_tool", "-change",
           "@executable_path/lib/libmlxc.dylib",
           "#{libexec}/libmlxc.dylib",
           "#{bin}/mlx-serve"

    system "install_name_tool", "-change",
           "@loader_path/libmlx.dylib",
           "#{libexec}/libmlx.dylib",
           "#{libexec}/libmlxc.dylib"

    # The server also links libmlx directly, through rpaths that reach neither bin/ nor libexec/.
    system "install_name_tool", "-change",
           "@rpath/libmlx.dylib",
           "#{libexec}/libmlx.dylib",
           "#{bin}/mlx-serve"

    # Tarballs up to v26.12.6 bundle libwebp with install_name @executable_path/lib/libwebp.dylib;
    # repoint to libexec since Homebrew splits bin/ and libexec/. Later tarballs ship none.
    if File.exist?("#{libexec}/libwebp.dylib")
      system "install_name_tool", "-change",
             "@executable_path/lib/libwebp.dylib",
             "#{libexec}/libwebp.dylib",
             "#{bin}/mlx-serve"
    end

    if File.exist?("#{libexec}/libllama.dylib")
      system "install_name_tool", "-change",
             "@executable_path/lib/libllama.dylib",
             "#{libexec}/libllama.dylib",
             "#{bin}/mlx-serve"
    end

    # Sushi's engine is dlopened as @rpath/libsushi_engine.dylib, which -change cannot repoint.
    system "install_name_tool", "-add_rpath", libexec.to_s, "#{bin}/mlx-serve"

    # Re-sign after rpath patching (hardened runtime invalidates on modification)
    system "codesign", "--force", "--sign", "-", "#{libexec}/libmlxc.dylib"
    system "codesign", "--force", "--sign", "-", "#{bin}/mlx-serve"
  end

  test do
    assert_match "mlx-serve", shell_output("#{bin}/mlx-serve --version 2>&1", 0)
    assert_match "Usage", shell_output("#{bin}/mlx-serve --help 2>&1", 0)
  end
end
