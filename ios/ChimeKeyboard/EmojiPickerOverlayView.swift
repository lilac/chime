import UIKit

/// Pure UIKit offline Emoji picker overlay (`UICollectionView`, O(1) cell reuse, < 200 KB RSS)
/// with persistent recent history and 6 curated categories so users never have to switch keyboards
/// just to send everyday Emoji.
@MainActor
final class EmojiPickerOverlayView: UIView,
    UICollectionViewDataSource,
    UICollectionViewDelegateFlowLayout,
    UIInputViewAudioFeedback
{
    var enableInputClicksWhenVisible: Bool { true }
    var hapticsEnabled: Bool = true

    var onSelectEmoji: ((String) -> Void)?
    var onBackspaceTap: (() -> Void)?
    var onClose: (() -> Void)?

    private struct Category {
        let icon: String
        let title: String
        let emojis: [String]
    }

    private static let recentDefaultsKey = "chime.recent.emojis.v1"
    private static let maxRecentCount = 28

    private static let defaultRecents: [String] = [
        "😂", "👍", "❤️", "😊", "🙏", "🎉", "🔥", "✨",
        "😅", "🤔", "👏", "💯", "🚀", "😎", "😭", "👌",
        "🥳", "🤝", "💡", "⚡", "🎯", "👀", "☕", "🌟",
    ]

    private static let staticCategories: [Category] = [
        Category(
            icon: "😀",
            title: "表情",
            emojis: [
                "😀", "😃", "😄", "😁", "😆", "😅", "🤣", "😂",
                "🙂", "🙃", "😉", "😊", "😇", "🥰", "😍", "🤩",
                "😘", "😗", "😚", "😋", "😛", "😜", "🤪", "😝",
                "🤑", "🤗", "🤭", "🤫", "🤔", "🤐", "🤨", "😐",
                "😑", "😶", "😏", "😒", "🙄", "😬", "😌", "😔",
                "😪", "😴", "😷", "🤒", "🤕", "🤢", "🤮", "🤧",
                "🥵", "🥶", "🥴", "😵", "🤯", "🤠", "🥳", "😎",
                "🤓", "🧐", "😕", "😟", "🙁", "😮", "😯", "😲",
                "😳", "🥺", "😦", "😧", "😨", "😰", "😥", "😢",
                "😭", "😱", "😖", "😣", "😞", "😓", "😩", "😫",
                "🥱", "😤", "😡", "😠", "🤬", "😈", "💀", "🤡",
            ]
        ),
        Category(
            icon: "👍",
            title: "手势",
            emojis: [
                "👋", "🤚", "🖐️", "✋", "🖖", "👌", "🤌", "🤏",
                "✌️", "🤞", "🤟", "🤘", "🤙", "👈", "👉", "👆",
                "👇", "☝️", "👍", "👎", "✊", "👊", "🤛", "🤜",
                "👏", "🙌", "👐", "🤲", "🤝", "🙏", "✍️", "💪",
                "🫡", "🫶", "❤️", "🧡", "💛", "💚", "💙", "💜",
                "🖤", "🤍", "🤎", "💔", "❤️‍🔥", "💕", "💖", "💯",
            ]
        ),
        Category(
            icon: "🐶",
            title: "自然",
            emojis: [
                "🐶", "🐱", "🐭", "🐹", "🐰", "🦊", "🐻", "🐼",
                "🐨", "🐯", "🦁", "🐮", "🐷", "🐸", "🐵", "🐔",
                "🐧", "🐦", "🐤", "🦆", "🦅", "🦉", "🐝", "🦋",
                "🐢", "🐍", "🐙", "🐬", "🐳", "🦈", "🌸", "🌺",
                "🌻", "🌹", "🌷", "🌱", "🌲", "🌳", "🍀", "🍁",
                "☀️", "🌤️", "⛅", "🌧️", "⛈️", "🌈", "❄️", "🌙",
            ]
        ),
        Category(
            icon: "☕",
            title: "美食",
            emojis: [
                "☕", "🍵", "🧋", "🍺", "🍻", "🥂", "🍷", "🥤",
                "🍎", "🍐", "🍊", "🍋", "🍌", "🍉", "🍇", "🍓",
                "🍑", "🍒", "🥭", "🍍", "🥑", "🍅", "🌽", "🥕",
                "🍞", "🥐", "🍔", "🍟", "🍕", "🌭", "🥪", "🌮",
                "🍜", "🍲", "🍛", "🍣", "🍱", "🥟", "🍤", "🍚",
                "🍰", "🎂", "🧁", "🍩", "🍪", "🍫", "🍦", "🍧",
            ]
        ),
        Category(
            icon: "🚀",
            title: "效率",
            emojis: [
                "🚀", "⚡", "🔥", "✨", "🌟", "💡", "🎯", "🎉",
                "🎊", "🏆", "🥇", "🎖️", "💻", "⌨️", "📱", "🖥️",
                "🔧", "🔨", "⚙️", "🧪", "🔬", "📊", "📈", "📉",
                "📝", "📌", "📎", "📅", "⏰", "⏳", "🔒", "🔑",
                "✅", "❌", "⚠️", "❓", "❗", "💬", "📢", "🔔",
                "✈️", "🚗", "🚄", "🏠", "🏢", "🗺️", "🌍", "🎵",
            ]
        ),
    ]

    private final class EmojiCell: UICollectionViewCell {
        static let reuseID = "ChimeEmojiCell"
        private let label = UILabel()

        override var isHighlighted: Bool {
            didSet {
                contentView.backgroundColor = isHighlighted
                    ? UIColor.label.withAlphaComponent(0.12)
                    : .clear
            }
        }

        override init(frame: CGRect) {
            super.init(frame: frame)
            contentView.layer.cornerRadius = 8
            label.font = .systemFont(ofSize: 28)
            label.textAlignment = .center
            label.frame = contentView.bounds
            label.autoresizingMask = [.flexibleWidth, .flexibleHeight]
            contentView.addSubview(label)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) {
            fatalError("init(coder:) is not supported")
        }

        func configure(_ emoji: String) {
            label.text = emoji
        }
    }

    private let topDivider = UIView()
    private let flowLayout = UICollectionViewFlowLayout()
    private lazy var collectionView = UICollectionView(frame: .zero, collectionViewLayout: flowLayout)
    private let bottomBar = UIStackView()
    private let abcButton = UIButton(type: .system)
    private var categoryButtons: [UIButton] = []
    private let backspaceButton = UIButton(type: .system)
    private let impactGenerator = UIImpactFeedbackGenerator(style: .light)

    private var recentEmojis: [String] = []
    private var selectedCategoryIndex: Int = 0

    override init(frame: CGRect) {
        super.init(frame: frame)
        recentEmojis = Self.loadRecents()
        impactGenerator.prepare()
        setupViews()
        applyTheme()
        registerForTraitChanges([UITraitUserInterfaceStyle.self]) { (self: Self, _) in
            self.applyTheme()
        }
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) is not supported")
    }

    private var currentEmojis: [String] {
        if selectedCategoryIndex == 0 {
            return recentEmojis.isEmpty ? Self.defaultRecents : recentEmojis
        }
        let idx = selectedCategoryIndex - 1
        guard idx >= 0, idx < Self.staticCategories.count else { return [] }
        return Self.staticCategories[idx].emojis
    }

    private static func loadRecents() -> [String] {
        let saved = ChimeAppGroup.sharedDefaults.stringArray(forKey: recentDefaultsKey) ?? []
        return saved.isEmpty ? defaultRecents : saved
    }

    private func recordRecent(_ emoji: String) {
        recentEmojis.removeAll { $0 == emoji }
        recentEmojis.insert(emoji, at: 0)
        if recentEmojis.count > Self.maxRecentCount {
            recentEmojis.removeLast(recentEmojis.count - Self.maxRecentCount)
        }
        ChimeAppGroup.sharedDefaults.set(recentEmojis, forKey: Self.recentDefaultsKey)
    }

    private func setupViews() {
        translatesAutoresizingMaskIntoConstraints = false

        topDivider.translatesAutoresizingMaskIntoConstraints = false
        addSubview(topDivider)

        flowLayout.scrollDirection = .vertical
        flowLayout.minimumInteritemSpacing = 2
        flowLayout.minimumLineSpacing = 4
        flowLayout.sectionInset = UIEdgeInsets(top: 6, left: 8, bottom: 6, right: 8)

        collectionView.translatesAutoresizingMaskIntoConstraints = false
        collectionView.backgroundColor = .clear
        collectionView.alwaysBounceVertical = true
        collectionView.showsVerticalScrollIndicator = false
        collectionView.contentInsetAdjustmentBehavior = .never
        collectionView.dataSource = self
        collectionView.delegate = self
        collectionView.register(EmojiCell.self, forCellWithReuseIdentifier: EmojiCell.reuseID)
        addSubview(collectionView)

        bottomBar.translatesAutoresizingMaskIntoConstraints = false
        bottomBar.axis = .horizontal
        bottomBar.alignment = .center
        bottomBar.distribution = .fillEqually
        bottomBar.spacing = 4
        bottomBar.isLayoutMarginsRelativeArrangement = true
        bottomBar.layoutMargins = UIEdgeInsets(top: 3, left: 6, bottom: 3, right: 6)
        addSubview(bottomBar)

        abcButton.setTitle("ABC", for: .normal)
        abcButton.titleLabel?.font = .systemFont(ofSize: 14, weight: .semibold)
        abcButton.layer.cornerRadius = 8
        abcButton.addTarget(self, action: #selector(handleCloseTap), for: .touchUpInside)
        bottomBar.addArrangedSubview(abcButton)

        let icons = ["🕒"] + Self.staticCategories.map(\.icon)
        for (idx, icon) in icons.enumerated() {
            let btn = UIButton(type: .system)
            btn.tag = idx
            btn.setTitle(icon, for: .normal)
            btn.titleLabel?.font = .systemFont(ofSize: 18)
            btn.layer.cornerRadius = 8
            btn.addTarget(self, action: #selector(handleCategoryTap(_:)), for: .touchUpInside)
            categoryButtons.append(btn)
            bottomBar.addArrangedSubview(btn)
        }

        let delCfg = UIImage.SymbolConfiguration(pointSize: 17, weight: .medium)
        backspaceButton.setImage(UIImage(systemName: "delete.left", withConfiguration: delCfg), for: .normal)
        backspaceButton.layer.cornerRadius = 8
        backspaceButton.addTarget(self, action: #selector(handleBackspaceTap), for: .touchUpInside)
        bottomBar.addArrangedSubview(backspaceButton)

        NSLayoutConstraint.activate([
            topDivider.topAnchor.constraint(equalTo: topAnchor),
            topDivider.leadingAnchor.constraint(equalTo: leadingAnchor),
            topDivider.trailingAnchor.constraint(equalTo: trailingAnchor),
            topDivider.heightAnchor.constraint(equalToConstant: 0.5),

            collectionView.topAnchor.constraint(equalTo: topDivider.bottomAnchor),
            collectionView.leadingAnchor.constraint(equalTo: leadingAnchor),
            collectionView.trailingAnchor.constraint(equalTo: trailingAnchor),
            collectionView.bottomAnchor.constraint(equalTo: bottomBar.topAnchor),

            bottomBar.leadingAnchor.constraint(equalTo: leadingAnchor),
            bottomBar.trailingAnchor.constraint(equalTo: trailingAnchor),
            bottomBar.bottomAnchor.constraint(equalTo: bottomAnchor),
            bottomBar.heightAnchor.constraint(equalToConstant: 38),
        ])
    }

    private func applyTheme() {
        let isDark = traitCollection.userInterfaceStyle == .dark
        backgroundColor = isDark
            ? UIColor(white: 0.14, alpha: 0.98)
            : UIColor(red: 0.87, green: 0.89, blue: 0.92, alpha: 0.98)
        topDivider.backgroundColor = isDark
            ? UIColor.white.withAlphaComponent(0.14)
            : UIColor.black.withAlphaComponent(0.12)
        let fg: UIColor = isDark ? .white : .label
        let btnBg = isDark ? UIColor.white.withAlphaComponent(0.10) : UIColor.black.withAlphaComponent(0.06)
        let activeBg = UIColor.systemBlue.withAlphaComponent(isDark ? 0.34 : 0.18)
        abcButton.tintColor = fg
        abcButton.backgroundColor = btnBg
        backspaceButton.tintColor = fg
        backspaceButton.backgroundColor = btnBg
        for btn in categoryButtons {
            btn.backgroundColor = (btn.tag == selectedCategoryIndex) ? activeBg : .clear
        }
    }

    func collectionView(_ collectionView: UICollectionView, numberOfItemsInSection section: Int) -> Int {
        currentEmojis.count
    }

    func collectionView(
        _ collectionView: UICollectionView,
        cellForItemAt indexPath: IndexPath
    ) -> UICollectionViewCell {
        guard let cell = collectionView.dequeueReusableCell(
            withReuseIdentifier: EmojiCell.reuseID,
            for: indexPath
        ) as? EmojiCell else {
            return UICollectionViewCell()
        }
        cell.configure(currentEmojis[indexPath.item])
        return cell
    }

    func collectionView(
        _ collectionView: UICollectionView,
        layout collectionViewLayout: UICollectionViewLayout,
        sizeForItemAt indexPath: IndexPath
    ) -> CGSize {
        let width = max(1, collectionView.bounds.width - 16)
        let cols: CGFloat = width >= 460 ? 10 : 7
        let itemWidth = floor((width - (cols - 1) * 2) / cols)
        return CGSize(width: max(36, itemWidth), height: 42)
    }

    func collectionView(_ collectionView: UICollectionView, didSelectItemAt indexPath: IndexPath) {
        collectionView.deselectItem(at: indexPath, animated: false)
        let list = currentEmojis
        guard indexPath.item >= 0, indexPath.item < list.count else { return }
        let emoji = list[indexPath.item]
        UIDevice.current.playInputClick()
        if hapticsEnabled {
            impactGenerator.impactOccurred(intensity: 0.34)
            impactGenerator.prepare()
        }
        recordRecent(emoji)
        onSelectEmoji?(emoji)
    }

    @objc private func handleCategoryTap(_ sender: UIButton) {
        UIDevice.current.playInputClick()
        selectedCategoryIndex = sender.tag
        applyTheme()
        collectionView.reloadData()
        collectionView.setContentOffset(.zero, animated: false)
    }

    @objc private func handleBackspaceTap() {
        UIDevice.current.playInputClick()
        onBackspaceTap?()
    }

    @objc private func handleCloseTap() {
        UIDevice.current.playInputClick()
        onClose?()
    }
}
