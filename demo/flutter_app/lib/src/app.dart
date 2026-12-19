/// App shell: rail on wide screens, bottom bar on phones.
library;

import 'package:flutter/material.dart';

import 'data/api_client.dart';
import 'data/models.dart';
import 'screens/compare_screen.dart';
import 'screens/draw_screen.dart';
import 'screens/provenance_screen.dart';
import 'theme.dart';

class HiraganaDemoApp extends StatelessWidget {
  const HiraganaDemoApp({super.key, required this.api, required this.report});

  final HiraganaApi api;
  final OfficialReport report;

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Hiragana 46',
    debugShowCheckedModeBanner: false,
    theme: buildTheme(),
    home: _Shell(api: api, report: report),
  );
}

class _Shell extends StatefulWidget {
  const _Shell({required this.api, required this.report});

  final HiraganaApi api;
  final OfficialReport report;

  @override
  State<_Shell> createState() => _ShellState();
}

class _ShellState extends State<_Shell> {
  int _index = 0;

  static const _destinations = [
    (Icons.edit_outlined, 'Vẽ'),
    (Icons.bar_chart_outlined, 'So sánh'),
    (Icons.description_outlined, 'Nguồn gốc'),
  ];

  @override
  Widget build(BuildContext context) {
    // Keep the drawing alive when switching tabs.
    final body = IndexedStack(
      index: _index,
      children: [
        DrawScreen(api: widget.api, report: widget.report),
        CompareScreen(report: widget.report),
        ProvenanceScreen(report: widget.report),
      ],
    );
    final wide = MediaQuery.sizeOf(context).width >= 900;

    if (!wide) {
      return Scaffold(
        body: SafeArea(child: body),
        bottomNavigationBar: NavigationBar(
          selectedIndex: _index,
          onDestinationSelected: (i) => setState(() => _index = i),
          destinations: [
            for (final (icon, label) in _destinations)
              NavigationDestination(icon: Icon(icon), label: label),
          ],
        ),
      );
    }

    return Scaffold(
      body: Row(
        children: [
          SizedBox(
            width: 240,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(16, 24, 16, 16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Padding(
                    padding: EdgeInsets.symmetric(horizontal: 12),
                    child: Text(
                      'Hiragana 46',
                      style: TextStyle(
                        fontSize: 17,
                        fontWeight: FontWeight.w600,
                        color: Palette.primary,
                      ),
                    ),
                  ),
                  const SizedBox(height: 4),
                  const Padding(
                    padding: EdgeInsets.symmetric(horizontal: 12),
                    child: Text(
                      'So sánh 4 CNN',
                      style: TextStyle(fontSize: 13, color: Palette.muted),
                    ),
                  ),
                  const SizedBox(height: 24),
                  for (final (i, (icon, label)) in _destinations.indexed) ...[
                    _NavRow(
                      icon: icon,
                      label: label,
                      selected: i == _index,
                      onTap: () => setState(() => _index = i),
                    ),
                    const SizedBox(height: 4),
                  ],
                ],
              ),
            ),
          ),
          const VerticalDivider(width: 1, color: Palette.hairline),
          Expanded(child: body),
        ],
      ),
    );
  }
}

class _NavRow extends StatelessWidget {
  const _NavRow({
    required this.icon,
    required this.label,
    required this.selected,
    required this.onTap,
  });

  final IconData icon;
  final String label;
  final bool selected;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Material(
    color: selected ? Palette.raised : Colors.transparent,
    borderRadius: BorderRadius.circular(8),
    child: InkWell(
      borderRadius: BorderRadius.circular(8),
      hoverColor: Palette.raised,
      onTap: onTap,
      child: SizedBox(
        height: 36,
        child: Row(
          children: [
            const SizedBox(width: 12),
            Icon(
              icon,
              size: 18,
              color: selected ? Palette.primary : Palette.muted,
            ),
            const SizedBox(width: 10),
            Text(
              label,
              style: TextStyle(
                fontSize: 14,
                color: selected ? Palette.primary : Palette.secondary,
                fontWeight: selected ? FontWeight.w500 : FontWeight.w400,
              ),
            ),
          ],
        ),
      ),
    ),
  );
}
