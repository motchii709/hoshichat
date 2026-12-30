package io.github.motchii709.hoshichat.engine.mitsume.lattice;

import java.util.List;

/**
 * Constants, learned edge-cap priority table, rendaku voicing rules, rule-generated reading entries,
 * and feature bucketing helpers ported verbatim from upstream {@code mitsume-core}.
 */
public final class MitsumeConstants {
    public static final int CELLS = 960;
    public static final int NO_RANK = 255;

    public static final int KIND_DICT = 1;
    public static final int KIND_SUDACHI = 2;
    public static final int KIND_NUM = 4;
    public static final int KIND_LATIN = 8;
    public static final int KIND_PASS = 16;
    /** Mask for the lower 5 bits carrying upstream Mitsume edge kinds. */
    public static final int KIND_MASK = 0x1F;

    // Provenance flags stored outside KIND_MASK so they never perturb Pruner's kind_emb index.
    public static final int FLAG_OVERLAY_USER = 1 << 8;
    public static final int FLAG_OVERLAY_SERVER = 1 << 9;
    public static final int FLAG_OVERLAY_EXTRA = 1 << 10;
    public static final int FLAG_RENDAKU = 1 << 11;

    public static final int DEFAULT_TOP_N = 60;
    public static final int DEFAULT_TOP_N_SUDACHI = 30;
    public static final int MAX_SPAN = 16;
    public static final int MAX_EDGES_PER_POSITION = 128;
    public static final int MAX_EXTRA_READING_CHARS = 32;
    public static final int EXTRA_LATTICE_PER_READING = 16;
    public static final int EXTRA_SAFE_COST_FLOOR = 7000;
    public static final int RENDAKU_COST_PENALTY = 1500;
    public static final int RENDAKU_RANK_OFFSET = 10;

    // Cross-reading trap constants from dictionary.rs
    public static final int CROSS_READING_GAP_MOZC = 1800;
    public static final int CROSS_READING_GAP_SUDACHI = 2500;
    public static final int CROSS_READING_MIN_MAIN_COST = 1000;
    public static final int CROSS_READING_DEMOTE_COST = 14500;

    /**
     * Learned edge-cap priority order from {@code mitsume-core/src/lexicon/cap.rs}.
     * Index: {@code ((source * 20 + rank) * 6 + readingLen - 1) * 4 + surfaceLen - 1}
     * (smaller value = kept first).
     */
    public static final int[] PRIORITY = {
            55, 56, 232, 57, 18, 16, 41, 65, 17, 21, 14, 52, 5, 11, 13, 6, 4, 8, 9, 2, 1, 7, 3, 0,
            168, 165, 166, 167, 22, 44, 425, 134, 24, 63, 36, 295, 43, 42, 37, 38, 32, 30, 33, 28, 49, 23, 25, 20,
            271, 272, 808, 273, 40, 75, 348, 163, 29, 131, 66, 155, 160, 81, 92, 111, 79, 73, 93, 105, 70, 51, 82, 91,
            247, 244, 245, 246, 47, 97, 455, 94, 58, 206, 76, 339, 195, 133, 306, 202, 145, 125, 140, 331, 103, 109, 67, 123,
            297, 876, 299, 300, 64, 113, 370, 180, 72, 307, 77, 301, 187, 191, 309, 152, 262, 239, 249, 363, 179, 138, 268, 252,
            285, 281, 282, 283, 71, 118, 378, 98, 78, 315, 154, 225, 293, 192, 630, 253, 241, 236, 204, 357, 275, 257, 319, 446,
            423, 420, 421, 422, 107, 220, 570, 153, 104, 502, 162, 223, 390, 330, 814, 332, 172, 143, 458, 495, 537, 743, 593, 643,
            517, 514, 515, 516, 101, 320, 557, 169, 69, 506, 227, 211, 341, 269, 769, 170, 385, 365, 642, 683, 510, 690, 551, 622,
            490, 487, 488, 489, 157, 266, 802, 408, 110, 588, 347, 428, 328, 291, 738, 215, 356, 345, 538, 651, 507, 677, 550, 559,
            544, 540, 541, 542, 102, 243, 748, 146, 95, 548, 106, 224, 407, 411, 767, 280, 284, 276, 321, 413, 176, 132, 194, 198,
            626, 916, 628, 629, 193, 522, 521, 288, 120, 633, 279, 242, 313, 311, 673, 251, 277, 289, 397, 142, 545, 652, 577, 552,
            440, 910, 453, 454, 135, 379, 367, 201, 274, 623, 90, 256, 372, 374, 625, 229, 255, 235, 326, 433, 150, 119, 158, 151,
            305, 302, 303, 304, 217, 61, 99, 88, 74, 634, 317, 177, 386, 388, 697, 360, 678, 890, 765, 817, 218, 310, 230, 221,
            395, 392, 393, 394, 233, 442, 475, 314, 203, 696, 865, 464, 547, 584, 688, 263, 558, 566, 601, 644, 466, 571, 476, 468,
            639, 636, 637, 638, 199, 649, 292, 821, 596, 609, 342, 572, 650, 645, 816, 835, 333, 324, 368, 334, 499, 589, 508, 500,
            724, 720, 721, 722, 100, 716, 359, 173, 597, 692, 312, 582, 473, 470, 672, 618, 484, 498, 523, 599, 361, 410, 373, 362,
            848, 845, 846, 847, 117, 728, 174, 175, 290, 684, 353, 389, 427, 444, 581, 267, 751, 894, 795, 782, 375, 430, 381, 376,
            668, 665, 666, 667, 164, 725, 526, 248, 231, 561, 798, 338, 448, 590, 127, 528, 327, 294, 486, 343, 451, 504, 462, 452,
            705, 702, 703, 704, 200, 533, 286, 287, 336, 730, 535, 676, 524, 585, 706, 186, 799, 903, 818, 844, 459, 460, 465, 461,
            747, 744, 745, 746, 183, 870, 258, 259, 477, 763, 619, 610, 387, 401, 560, 214, 399, 391, 438, 400, 434, 435, 441, 436,
            781, 953, 947, 892, 130, 80, 739, 815, 116, 415, 54, 371, 115, 128, 87, 53, 141, 86, 34, 35, 12, 31, 15, 10,
            437, 944, 925, 467, 161, 228, 757, 849, 83, 532, 121, 403, 19, 261, 182, 147, 144, 136, 68, 96, 39, 62, 26, 27,
            740, 898, 945, 758, 216, 445, 840, 868, 210, 617, 114, 406, 250, 355, 469, 212, 265, 308, 350, 171, 48, 45, 60, 46,
            807, 958, 950, 822, 226, 369, 806, 591, 344, 579, 139, 497, 50, 414, 611, 209, 380, 383, 679, 237, 208, 527, 178, 124,
            563, 932, 939, 934, 219, 671, 753, 912, 574, 774, 159, 530, 409, 398, 485, 366, 620, 658, 786, 405, 788, 879, 850, 857,
            621, 931, 942, 632, 337, 659, 805, 855, 384, 749, 85, 862, 576, 586, 830, 238, 424, 431, 613, 318, 185, 439, 89, 108,
            518, 921, 937, 539, 316, 694, 923, 914, 346, 520, 59, 729, 534, 567, 851, 234, 323, 329, 213, 354, 719, 837, 768, 783,
            792, 948, 796, 797, 205, 735, 917, 896, 811, 707, 148, 755, 600, 607, 824, 447, 429, 412, 575, 529, 752, 861, 779, 785,
            701, 698, 699, 700, 349, 893, 838, 918, 635, 270, 254, 715, 555, 592, 793, 264, 449, 432, 479, 587, 149, 112, 181, 156,
            648, 936, 653, 654, 278, 553, 823, 882, 322, 859, 472, 858, 605, 615, 771, 351, 512, 501, 562, 656, 693, 803, 718, 695,
            734, 731, 732, 733, 450, 880, 906, 913, 525, 614, 340, 863, 549, 655, 794, 126, 895, 946, 915, 909, 775, 842, 778, 787,
            660, 940, 681, 682, 222, 911, 908, 881, 196, 777, 573, 578, 812, 943, 240, 899, 364, 352, 471, 396, 661, 776, 680, 662,
            875, 957, 877, 878, 296, 869, 897, 927, 377, 833, 536, 727, 513, 505, 685, 670, 583, 556, 647, 674, 741, 828, 754, 742,
            762, 759, 760, 761, 404, 801, 930, 888, 260, 873, 872, 723, 717, 709, 832, 804, 885, 938, 891, 900, 184, 129, 190, 188,
            854, 956, 866, 867, 456, 951, 887, 922, 714, 871, 933, 886, 640, 627, 791, 800, 546, 864, 612, 122, 809, 853, 813, 810,
            713, 710, 711, 712, 382, 949, 904, 901, 189, 819, 358, 554, 773, 772, 841, 852, 519, 843, 543, 207, 663, 726, 675, 664,
            480, 481, 482, 483, 641, 874, 941, 920, 790, 780, 335, 756, 669, 657, 820, 708, 496, 478, 509, 503, 686, 736, 691, 687,
            491, 492, 493, 494, 325, 884, 929, 784, 531, 789, 631, 750, 905, 954, 935, 928, 856, 926, 860, 883, 603, 624, 608, 604,
            829, 825, 826, 827, 511, 902, 689, 924, 84, 770, 580, 298, 474, 457, 766, 606, 426, 402, 443, 463, 594, 616, 598, 595,
            416, 417, 418, 419, 889, 959, 952, 955, 197, 919, 602, 836, 646, 737, 764, 137, 831, 907, 839, 834, 564, 568, 569, 565,
    };

    /** Static rule entry matching {@code mitsume-core/src/lexicon/rules.rs}. */
    public record Rule(String reading, int length, int kind, String[] surfaces) {
    }

    private static final List<Rule> RULES_A = List.of(
            new Rule("あい", 2, KIND_LATIN, new String[]{"I", "i", "Ｉ", "ｉ"}),
            new Rule("あっと", 3, KIND_LATIN, new String[]{"@", "＠"}),
            new Rule("あんど", 3, KIND_LATIN, new String[]{"&", "＆"}),
            new Rule("あーる", 3, KIND_LATIN, new String[]{"R", "r", "Ｒ", "ｒ"})
    );
    private static final List<Rule> RULES_I = List.of(
            new Rule("いこーる", 4, KIND_LATIN, new String[]{"=", "＝"}),
            new Rule("いちにち", 4, KIND_NUM, new String[]{"1日", "一日", "１日"}),
            new Rule("いつか", 3, KIND_NUM, new String[]{"5日", "五日", "５日"}),
            new Rule("いつつ", 3, KIND_NUM, new String[]{"5つ", "５つ"}),
            new Rule("いー", 2, KIND_LATIN, new String[]{"E", "e", "Ｅ", "ｅ"})
    );
    private static final List<Rule> RULES_E = List.of(
            new Rule("えい", 2, KIND_LATIN, new String[]{"A", "a", "Ａ", "ａ"}),
            new Rule("えいち", 3, KIND_LATIN, new String[]{"H", "h", "Ｈ", "ｈ"}),
            new Rule("えす", 2, KIND_LATIN, new String[]{"S", "s", "Ｓ", "ｓ"}),
            new Rule("えっくす", 4, KIND_LATIN, new String[]{"X", "x", "Ｘ", "ｘ"}),
            new Rule("えっち", 3, KIND_LATIN, new String[]{"H", "h", "Ｈ", "ｈ"}),
            new Rule("えぬ", 2, KIND_LATIN, new String[]{"N", "n", "Ｎ", "ｎ"}),
            new Rule("えふ", 2, KIND_LATIN, new String[]{"F", "f", "Ｆ", "ｆ"}),
            new Rule("えむ", 2, KIND_LATIN, new String[]{"M", "m", "Ｍ", "ｍ"}),
            new Rule("える", 2, KIND_LATIN, new String[]{"L", "l", "Ｌ", "ｌ"}),
            new Rule("えー", 2, KIND_LATIN, new String[]{"A", "a", "Ａ", "ａ"})
    );
    private static final List<Rule> RULES_O = List.of(
            new Rule("おー", 2, KIND_LATIN, new String[]{"O", "o", "Ｏ", "ｏ"})
    );
    private static final List<Rule> RULES_KI = List.of(
            new Rule("きゅー", 3, KIND_LATIN, new String[]{"Q", "q", "Ｑ", "ｑ"})
    );
    private static final List<Rule> RULES_KE = List.of(
            new Rule("けい", 2, KIND_LATIN, new String[]{"K", "k", "Ｋ", "ｋ"}),
            new Rule("けー", 2, KIND_LATIN, new String[]{"K", "k", "Ｋ", "ｋ"})
    );
    private static final List<Rule> RULES_KO = List.of(
            new Rule("ここのか", 4, KIND_NUM, new String[]{"9日", "九日", "９日"}),
            new Rule("ここのつ", 4, KIND_NUM, new String[]{"9つ", "９つ"})
    );
    private static final List<Rule> RULES_SA = List.of(
            new Rule("さんじゅういちにち", 9, KIND_NUM, new String[]{"31日", "三十一日", "３１日"}),
            new Rule("さんじゅうにち", 7, KIND_NUM, new String[]{"30日", "三十日", "３０日"})
    );
    private static final List<Rule> RULES_SHI = List.of(
            new Rule("しー", 2, KIND_LATIN, new String[]{"C", "c", "Ｃ", "ｃ"})
    );
    private static final List<Rule> RULES_JI_JUU = List.of(
            new Rule("じゅういちにち", 7, KIND_NUM, new String[]{"11日", "十一日", "１１日"}),
            new Rule("じゅうきゅうにち", 8, KIND_NUM, new String[]{"19日", "十九日", "１９日"}),
            new Rule("じゅうくにち", 6, KIND_NUM, new String[]{"19日", "十九日", "１９日"}),
            new Rule("じゅうごにち", 6, KIND_NUM, new String[]{"15日", "十五日", "１５日"}),
            new Rule("じゅうさんにち", 7, KIND_NUM, new String[]{"13日", "十三日", "１３日"}),
            new Rule("じゅうしちにち", 7, KIND_NUM, new String[]{"17日", "十七日", "１７日"}),
            new Rule("じゅうななにち", 7, KIND_NUM, new String[]{"17日", "十七日", "１７日"}),
            new Rule("じゅうににち", 6, KIND_NUM, new String[]{"12日", "十二日", "１２日"}),
            new Rule("じゅうはちにち", 7, KIND_NUM, new String[]{"18日", "十八日", "１８日"}),
            new Rule("じゅうよっか", 6, KIND_NUM, new String[]{"14日", "十四日", "１４日"}),
            new Rule("じゅうろくにち", 7, KIND_NUM, new String[]{"16日", "十六日", "１６日"})
    );
    private static final List<Rule> RULES_JI = List.of(
            new Rule("じぇい", 3, KIND_LATIN, new String[]{"J", "j", "Ｊ", "ｊ"}),
            new Rule("じぇー", 3, KIND_LATIN, new String[]{"J", "j", "Ｊ", "ｊ"}),
            new Rule("じー", 2, KIND_LATIN, new String[]{"G", "g", "Ｇ", "ｇ"})
    );
    private static final List<Rule> RULES_SU = List.of(
            new Rule("すらっしゅ", 5, KIND_LATIN, new String[]{"/", "／"})
    );
    private static final List<Rule> RULES_ZU = List.of(
            new Rule("ずぃー", 3, KIND_LATIN, new String[]{"Z", "z", "Ｚ", "ｚ"})
    );
    private static final List<Rule> RULES_ZE = List.of(
            new Rule("ぜっと", 3, KIND_LATIN, new String[]{"Z", "z", "Ｚ", "ｚ"})
    );
    private static final List<Rule> RULES_DA = List.of(
            new Rule("だぶりゅ", 4, KIND_LATIN, new String[]{"W", "w", "Ｗ", "ｗ"}),
            new Rule("だぶりゅー", 5, KIND_LATIN, new String[]{"W", "w", "Ｗ", "ｗ"}),
            new Rule("だぶる", 3, KIND_LATIN, new String[]{"W", "w", "Ｗ", "ｗ"})
    );
    private static final List<Rule> RULES_TSU = List.of(
            new Rule("ついたち", 4, KIND_NUM, new String[]{"1日", "一日", "１日"})
    );
    private static final List<Rule> RULES_TE = List.of(
            new Rule("てぃ", 2, KIND_LATIN, new String[]{"T", "t", "Ｔ", "ｔ"}),
            new Rule("てぃー", 3, KIND_LATIN, new String[]{"T", "t", "Ｔ", "ｔ"}),
            new Rule("てー", 2, KIND_LATIN, new String[]{"T", "t", "Ｔ", "ｔ"})
    );
    private static final List<Rule> RULES_DE = List.of(
            new Rule("でぃ", 2, KIND_LATIN, new String[]{"D", "d", "Ｄ", "ｄ"}),
            new Rule("でぃー", 3, KIND_LATIN, new String[]{"D", "d", "Ｄ", "ｄ"}),
            new Rule("でー", 2, KIND_LATIN, new String[]{"D", "d", "Ｄ", "ｄ"})
    );
    private static final List<Rule> RULES_TO = List.of(
            new Rule("とおか", 3, KIND_NUM, new String[]{"10日", "十日", "１０日"}),
            new Rule("とうか", 3, KIND_NUM, new String[]{"10日", "十日", "１０日"})
    );
    private static final List<Rule> RULES_DO = List.of(
            new Rule("どっと", 3, KIND_LATIN, new String[]{".", "．"})
    );
    private static final List<Rule> RULES_NA = List.of(
            new Rule("ななつ", 3, KIND_NUM, new String[]{"7つ", "７つ"}),
            new Rule("なぬか", 3, KIND_NUM, new String[]{"7日", "七日", "７日"}),
            new Rule("なのか", 3, KIND_NUM, new String[]{"7日", "七日", "７日"})
    );
    private static final List<Rule> RULES_NI_JUU = List.of(
            new Rule("にじゅういちにち", 8, KIND_NUM, new String[]{"21日", "二十一日", "２１日"}),
            new Rule("にじゅうきゅうにち", 9, KIND_NUM, new String[]{"29日", "二十九日", "２９日"}),
            new Rule("にじゅうくにち", 7, KIND_NUM, new String[]{"29日", "二十九日", "２９日"}),
            new Rule("にじゅうごにち", 7, KIND_NUM, new String[]{"25日", "二十五日", "２５日"}),
            new Rule("にじゅうさんにち", 8, KIND_NUM, new String[]{"23日", "二十三日", "２３日"}),
            new Rule("にじゅうしちにち", 8, KIND_NUM, new String[]{"27日", "二十七日", "２７日"}),
            new Rule("にじゅうななにち", 8, KIND_NUM, new String[]{"27日", "二十七日", "２７日"}),
            new Rule("にじゅうににち", 7, KIND_NUM, new String[]{"22日", "二十二日", "２２日"}),
            new Rule("にじゅうはちにち", 8, KIND_NUM, new String[]{"28日", "二十八日", "２８日"}),
            new Rule("にじゅうよっか", 7, KIND_NUM, new String[]{"24日", "二十四日", "２４日"}),
            new Rule("にじゅうろくにち", 8, KIND_NUM, new String[]{"26日", "二十六日", "２６日"})
    );
    private static final List<Rule> RULES_HA = List.of(
            new Rule("はいふん", 4, KIND_LATIN, new String[]{"-", "－"}),
            new Rule("はつか", 3, KIND_NUM, new String[]{"20日", "二十日", "２０日"})
    );
    private static final List<Rule> RULES_PA = List.of(
            new Rule("ぱーせんと", 5, KIND_LATIN, new String[]{"%", "％"})
    );
    private static final List<Rule> RULES_HI = List.of(
            new Rule("ひとつ", 3, KIND_NUM, new String[]{"1つ", "１つ"}),
            new Rule("ひとり", 3, KIND_NUM, new String[]{"1人", "１人"})
    );
    private static final List<Rule> RULES_BI = List.of(
            new Rule("びー", 2, KIND_LATIN, new String[]{"B", "b", "Ｂ", "ｂ"})
    );
    private static final List<Rule> RULES_PI = List.of(
            new Rule("ぴー", 2, KIND_LATIN, new String[]{"P", "p", "Ｐ", "ｐ"})
    );
    private static final List<Rule> RULES_FU = List.of(
            new Rule("ふたつ", 3, KIND_NUM, new String[]{"2つ", "２つ"}),
            new Rule("ふたり", 3, KIND_NUM, new String[]{"2人", "２人"}),
            new Rule("ふつか", 3, KIND_NUM, new String[]{"2日", "二日", "２日"})
    );
    private static final List<Rule> RULES_BU = List.of(
            new Rule("ぶい", 2, KIND_LATIN, new String[]{"V", "v", "Ｖ", "ｖ"})
    );
    private static final List<Rule> RULES_PU = List.of(
            new Rule("ぷらす", 3, KIND_LATIN, new String[]{"+", "＋"})
    );
    private static final List<Rule> RULES_MA = List.of(
            new Rule("まいなす", 4, KIND_LATIN, new String[]{"-", "－"})
    );
    private static final List<Rule> RULES_MI = List.of(
            new Rule("みっか", 3, KIND_NUM, new String[]{"3日", "三日", "３日"}),
            new Rule("みっつ", 3, KIND_NUM, new String[]{"3つ", "３つ"})
    );
    private static final List<Rule> RULES_MU = List.of(
            new Rule("むいか", 3, KIND_NUM, new String[]{"6日", "六日", "６日"}),
            new Rule("むっつ", 3, KIND_NUM, new String[]{"6つ", "６つ"})
    );
    private static final List<Rule> RULES_YA = List.of(
            new Rule("やっつ", 3, KIND_NUM, new String[]{"8つ", "８つ"})
    );
    private static final List<Rule> RULES_YU = List.of(
            new Rule("ゆー", 2, KIND_LATIN, new String[]{"U", "u", "Ｕ", "ｕ"})
    );
    private static final List<Rule> RULES_YO = List.of(
            new Rule("ようか", 3, KIND_NUM, new String[]{"8日", "八日", "８日"}),
            new Rule("よっか", 3, KIND_NUM, new String[]{"4日", "四日", "４日"}),
            new Rule("よっつ", 3, KIND_NUM, new String[]{"4つ", "４つ"})
    );
    private static final List<Rule> RULES_WA = List.of(
            new Rule("わい", 2, KIND_LATIN, new String[]{"Y", "y", "Ｙ", "ｙ"})
    );
    private static final List<Rule> RULES_VU = List.of(
            new Rule("ゔぃー", 3, KIND_LATIN, new String[]{"V", "v", "Ｖ", "ｖ"})
    );

    private MitsumeConstants() {
    }

    /** Returns rule-based lattice entries whose reading starts with {@code first}. */
    public static List<Rule> rulesStartingWith(char first, String suffix) {
        return switch (first) {
            case 'あ' -> RULES_A;
            case 'い' -> RULES_I;
            case 'え' -> RULES_E;
            case 'お' -> RULES_O;
            case 'き' -> RULES_KI;
            case 'け' -> RULES_KE;
            case 'こ' -> RULES_KO;
            case 'さ' -> RULES_SA;
            case 'し' -> RULES_SHI;
            case 'じ' -> suffix.startsWith("じゅう") ? RULES_JI_JUU : RULES_JI;
            case 'す' -> RULES_SU;
            case 'ず' -> RULES_ZU;
            case 'ぜ' -> RULES_ZE;
            case 'だ' -> RULES_DA;
            case 'つ' -> RULES_TSU;
            case 'て' -> RULES_TE;
            case 'で' -> RULES_DE;
            case 'と' -> RULES_TO;
            case 'ど' -> RULES_DO;
            case 'な' -> RULES_NA;
            case 'に' -> suffix.startsWith("にじゅう") ? RULES_NI_JUU : List.of();
            case 'は' -> RULES_HA;
            case 'ぱ' -> RULES_PA;
            case 'ひ' -> RULES_HI;
            case 'び' -> RULES_BI;
            case 'ぴ' -> RULES_PI;
            case 'ふ' -> RULES_FU;
            case 'ぶ' -> RULES_BU;
            case 'ぷ' -> RULES_PU;
            case 'ま' -> RULES_MA;
            case 'み' -> RULES_MI;
            case 'む' -> RULES_MU;
            case 'や' -> RULES_YA;
            case 'ゆ' -> RULES_YU;
            case 'よ' -> RULES_YO;
            case 'わ' -> RULES_WA;
            case 'ゔ' -> RULES_VU;
            default -> List.of();
        };
    }

    /**
     * Learned cap priority for an edge (lower value = kept first).
     * Extra-dictionary edges sort strictly after system and rule edges.
     */
    public static int capPriority(int mozcRank, int sudachiRank, int readingLen, int surfaceLen, boolean fromExtra) {
        if (fromExtra) {
            return readingLen >= 3 ? CELLS + 1 : CELLS + 2;
        }
        int source;
        int rank;
        if (mozcRank < NO_RANK) {
            source = 0;
            rank = mozcRank;
        } else if (sudachiRank < NO_RANK) {
            source = 1;
            rank = sudachiRank;
        } else {
            return CELLS;
        }
        int r = Math.max(1, Math.min(readingLen, 6));
        int s = Math.max(1, Math.min(surfaceLen, 4));
        return PRIORITY[((source * 20 + Math.min(rank, 19)) * 6 + r - 1) * 4 + s - 1];
    }

    /**
     * Unvoices a dakuten hiragana character for rendaku compound lookup.
     * Excludes handakuten ({@code ぱぴぷぺぽ}) matching upstream {@code lexicon.rs}.
     * Returns {@code 0} when {@code c} is not a rendaku-eligible voiced kana.
     */
    public static char unvoice(char c) {
        return switch (c) {
            case 'が' -> 'か';
            case 'ぎ' -> 'き';
            case 'ぐ' -> 'く';
            case 'げ' -> 'け';
            case 'ご' -> 'こ';
            case 'ざ' -> 'さ';
            case 'じ' -> 'し';
            case 'ず' -> 'す';
            case 'ぜ' -> 'せ';
            case 'ぞ' -> 'そ';
            case 'だ' -> 'た';
            case 'ぢ' -> 'ち';
            case 'づ' -> 'つ';
            case 'で' -> 'て';
            case 'ど' -> 'と';
            case 'ば' -> 'は';
            case 'び' -> 'ひ';
            case 'ぶ' -> 'ふ';
            case 'べ' -> 'へ';
            case 'ぼ' -> 'ほ';
            default -> 0;
        };
    }

    public static char kataToHira(char c) {
        return (c >= '\u30A1' && c <= '\u30F6') ? (char) (c - 0x60) : c;
    }

    public static char hiraToKata(char c) {
        return (c >= '\u3041' && c <= '\u3096') ? (char) (c + 0x60) : c;
    }

    public static String toHiragana(String text) {
        StringBuilder sb = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); i++) {
            sb.append(kataToHira(text.charAt(i)));
        }
        return sb.toString();
    }

    public static boolean containsKanji(String s) {
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if ((c >= '\u4E00' && c <= '\u9FFF') || (c >= '\u3400' && c <= '\u4DBF') || c == '\u3005') {
                return true;
            }
        }
        return false;
    }

    public static boolean isPureHiragana(String s) {
        if (s.isEmpty()) {
            return false;
        }
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!((c >= '\u3041' && c <= '\u3096') || c == 'ー')) {
                return false;
            }
        }
        return true;
    }

    public static boolean isPureKana(String s) {
        if (s.isEmpty()) {
            return false;
        }
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (!((c >= '\u3041' && c <= '\u3096') || (c >= '\u30A1' && c <= '\u30FA') || c == 'ー')) {
                return false;
            }
        }
        return true;
    }

    /** Returns the alternate ASCII/full-width spelling of {@code c}, or {@code 0} if none. */
    public static char widthVariant(char c) {
        if (c >= '!' && c <= '~') {
            return (char) (c + 0xFEE0);
        }
        if (c >= '！' && c <= '～') {
            return (char) (c - 0xFEE0);
        }
        return 0;
    }

    /** Feature rank bucket matching {@code mitsume-core/src/features.rs}. */
    public static int rankBucket(int rank) {
        if (rank >= NO_RANK) {
            return 7;
        }
        if (rank < 5) {
            return Math.max(0, rank);
        }
        if (rank < 10) {
            return 5;
        }
        return 6;
    }

    /** Feature cost bucket matching {@code mitsume-core/src/features.rs}. */
    public static int costBucket(int cost) {
        if (cost < 0) {
            return 0;
        }
        return 1 + Math.min(cost / 1000, 14);
    }

    /** Packs Mozc and Sudachi ranks into {@code LatticeEdge.lid()}. */
    public static int packRanks(int mozcRank, int sudachiRank) {
        return (mozcRank & 0xFFFF) | ((sudachiRank & 0xFFFF) << 16);
    }

    public static int unpackMozcRank(int lid) {
        return lid & 0xFFFF;
    }

    public static int unpackSudachiRank(int lid) {
        return (lid >>> 16) & 0xFFFF;
    }
}
