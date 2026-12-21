class VortexCfd < Formula
  desc "Agent-forward Rust CFD solver suite (LBM, RANS, Compressible, CHT)"
  homepage "https://github.com/ajeet-krish/vortex-cfd"
  version "3.0.0-alpha.1"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/ajeet-krish/vortex-cfd/releases/download/v#{version}/vortex-cfd-aarch64-apple-darwin.tar.gz"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/ajeet-krish/vortex-cfd/releases/download/v#{version}/vortex-cfd-aarch64-unknown-linux-gnu.tar.gz"
    else
      url "https://github.com/ajeet-krish/vortex-cfd/releases/download/v#{version}/vortex-cfd-x86_64-unknown-linux-gnu.tar.gz"
    end
  end

  def install
    bin.install "bin/vortex"
  end

  test do
    assert_match "schema_version", shell_output("#{bin}/vortex capabilities --json")
  end
end
