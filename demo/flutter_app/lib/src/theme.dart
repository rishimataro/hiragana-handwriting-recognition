/// Visual tokens: practice-paper neutrals, sumi ink and one vermilion accent.
library;

import 'package:flutter/material.dart';

abstract final class Palette {
  static const page = Color(0xFFF6F5F1);
  static const card = Color(0xFFFFFFFF);
  static const raised = Color(0xFFEFEDE7);
  static const hairline = Color(0x141C1B19); // primary text at 8%
  static const primary = Color(0xFF1C1B19);
  static const secondary = Color(0xFF56524B);
  static const muted = Color(0xFF6F6A62);
  static const guide = Color(0xFFE3DFD6);

  /// Shu-niku vermilion; 6.0:1 on white, used for the stamp and the lead bar.
  static const accent = Color(0xFFB4321F);
  static const accentWash = Color(0xFFF7E6E2);
  static const negative = Color(0xFFB42318);
}

const tabular = [FontFeature.tabularFigures()];

/// Kana glyphs render in a Japanese face; Latin stays in the UI face.
const kanaLocale = Locale('ja');

ThemeData buildTheme() {
  final base = ThemeData(
    useMaterial3: true,
    colorScheme: ColorScheme.fromSeed(
      seedColor: Palette.accent,
      surface: Palette.page,
    ).copyWith(primary: Palette.primary, onPrimary: Palette.card),
    scaffoldBackgroundColor: Palette.page,
    splashFactory: NoSplash.splashFactory,
  );
  const text = TextTheme(
    headlineSmall: TextStyle(
      fontSize: 28,
      height: 1.15,
      fontWeight: FontWeight.w500,
      color: Palette.primary,
    ),
    titleMedium: TextStyle(
      fontSize: 16,
      height: 1.4,
      fontWeight: FontWeight.w500,
      color: Palette.primary,
    ),
    bodyMedium: TextStyle(fontSize: 14, height: 1.5, color: Palette.primary),
    bodySmall: TextStyle(fontSize: 13, height: 1.5, color: Palette.secondary),
    labelSmall: TextStyle(
      fontSize: 12,
      height: 1.35,
      color: Palette.muted,
      letterSpacing: 0,
    ),
  );
  final controlShape = RoundedRectangleBorder(
    borderRadius: BorderRadius.circular(8),
  );
  return base.copyWith(
    textTheme: text,
    dividerTheme: const DividerThemeData(
      color: Palette.hairline,
      space: 1,
      thickness: 1,
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        backgroundColor: Palette.primary,
        foregroundColor: Palette.card,
        minimumSize: const Size(0, 44),
        padding: const EdgeInsets.symmetric(horizontal: 20),
        shape: controlShape,
        textStyle: const TextStyle(fontSize: 14, fontWeight: FontWeight.w500),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        foregroundColor: Palette.primary,
        backgroundColor: Palette.card,
        minimumSize: const Size(0, 44),
        padding: const EdgeInsets.symmetric(horizontal: 16),
        side: const BorderSide(color: Palette.hairline),
        shape: controlShape,
        textStyle: const TextStyle(fontSize: 14, fontWeight: FontWeight.w500),
      ),
    ),
    iconButtonTheme: IconButtonThemeData(
      style: IconButton.styleFrom(
        foregroundColor: Palette.secondary,
        shape: controlShape,
      ),
    ),
    navigationRailTheme: const NavigationRailThemeData(
      backgroundColor: Palette.page,
      indicatorColor: Palette.raised,
      selectedIconTheme: IconThemeData(color: Palette.primary, size: 18),
      unselectedIconTheme: IconThemeData(color: Palette.muted, size: 18),
      selectedLabelTextStyle: TextStyle(
        fontSize: 14,
        color: Palette.primary,
        fontWeight: FontWeight.w500,
      ),
      unselectedLabelTextStyle: TextStyle(
        fontSize: 14,
        color: Palette.secondary,
      ),
    ),
    navigationBarTheme: NavigationBarThemeData(
      backgroundColor: Palette.card,
      indicatorColor: Palette.raised,
      height: 64,
      iconTheme: WidgetStateProperty.resolveWith(
        (s) => IconThemeData(
          size: 18,
          color: s.contains(WidgetState.selected)
              ? Palette.primary
              : Palette.muted,
        ),
      ),
      labelTextStyle: WidgetStateProperty.resolveWith(
        (s) => TextStyle(
          fontSize: 12,
          color: s.contains(WidgetState.selected)
              ? Palette.primary
              : Palette.secondary,
        ),
      ),
    ),
  );
}

/// White card with a hairline; radius 12 so inner 8px controls nest at 4px padding.
class PaperCard extends StatelessWidget {
  const PaperCard({
    super.key,
    required this.child,
    this.padding = const EdgeInsets.all(20),
  });

  final Widget child;
  final EdgeInsetsGeometry padding;

  @override
  Widget build(BuildContext context) => Container(
    padding: padding,
    decoration: BoxDecoration(
      color: Palette.card,
      borderRadius: BorderRadius.circular(12),
      border: Border.all(color: Palette.hairline),
    ),
    child: child,
  );
}

String percent(double ratio) => '${(ratio * 100).toStringAsFixed(2)}%';

/// Vietnamese thousands separator: 2415 -> 2.415.
String grouped(int value) => value.toString().replaceAllMapped(
  RegExp(r'\B(?=(\d{3})+(?!\d))'),
  (_) => '.',
);
