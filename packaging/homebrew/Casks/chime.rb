cask "chime" do
  arch arm: "arm64"

  version "0.35.0"
  sha256 "0f7d19b58a13ee4fd40efb18d2ede8e637d1281ae4c02300efd25ec2f223f4df"

  url "https://github.com/tyrchen/chime/releases/download/v#{version}/Chime-v#{version}-macos-#{arch}.pkg",
      verified: "github.com/tyrchen/chime/"
  name "Chime"
  desc "100% offline Apple Silicon neural Chinese Pinyin IME & bilingual voice dictation"
  homepage "https://tyrchen.github.io/chime/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :sonoma"
  depends_on arch: :arm64

  pkg "Chime-v#{version}-macos-#{arch}.pkg"

  uninstall pkgutil: "app.tyrchen.inputmethod.Chime.pkg",
            quit:    "app.tyrchen.inputmethod.Chime"

  zap trash: [
    "~/Library/Application Support/Chime",
    "~/Library/Input Methods/Chime.app",
    "~/Library/Preferences/app.tyrchen.inputmethod.Chime.plist",
  ]
end
