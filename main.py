#!/usr/bin/env python3
"""
Trading Game - Sistem de Simulare Competitivă pentru Descoperirea
Ponderilor Optime ale Indicatorilor Tehnici.

Entry point pentru rularea jocului.
"""

import sys
import logging
from datetime import datetime
from typing import List

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def print_banner():
    """Afișează banner-ul jocului."""
    banner = """
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                              ║
║     ████████╗██████╗  █████╗ ██████╗ ██╗███╗   ██╗ ██████╗                   ║
║     ╚══██╔══╝██╔══██╗██╔══██╗██╔══██╗██║████╗  ██║██╔════╝                   ║
║        ██║   ██████╔╝███████║██║  ██║██║██╔██╗ ██║██║  ███╗                  ║
║        ██║   ██╔══██╗██╔══██║██║  ██║██║██║╚██╗██║██║   ██║                  ║
║        ██║   ██║  ██║██║  ██║██████╔╝██║██║ ╚████║╚██████╔╝                  ║
║        ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚═╝╚═╝  ╚═══╝ ╚═════╝                  ║
║                                                                              ║
║                    ██████╗  █████╗ ███╗   ███╗███████╗                       ║
║                   ██╔════╝ ██╔══██╗████╗ ████║██╔════╝                       ║
║                   ██║  ███╗███████║██╔████╔██║█████╗                         ║
║                   ██║   ██║██╔══██║██║╚██╔╝██║██╔══╝                         ║
║                   ╚██████╔╝██║  ██║██║ ╚═╝ ██║███████╗                       ║
║                    ╚═════╝ ╚═╝  ╚═╝╚═╝     ╚═╝╚══════╝                       ║
║                                                                              ║
║          Simulare Competitivă pentru Descoperirea Ponderilor Optime          ║
║                        ale Indicatorilor Tehnici                             ║
║                                                                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
    """
    print(banner)


def check_dependencies():
    """Verifică dependențele necesare."""
    required = ['numpy', 'pandas']
    missing = []

    for module in required:
        try:
            __import__(module)
        except ImportError:
            missing.append(module)

    if missing:
        logger.error(f"Module lipsă: {', '.join(missing)}")
        logger.error("Rulați: pip install -r requirements.txt")
        return False

    return True


def run_demo():
    """Rulează un demo al sistemului."""
    from config.settings import (
        INITIAL_CAPITAL,
        GAME_PARAMETERS,
        DATA_SEGMENTS
    )
    from core.crupier import Crupier
    from core.costs import CostCalculator
    from metrics.risk_adjusted import RiskAdjustedMetrics
    from metrics.composite_score import CompositeScoreCalculator

    print("\n" + "=" * 80)
    print("DEMO - Testare Componente Sistem")
    print("=" * 80)

    # Test Cost Calculator
    print("\n[1] Test Cost Calculator")
    print("-" * 40)
    cost_calc = CostCalculator()
    executie = cost_calc.calculeaza_executie_completa(
        actiune='BUY',
        cantitate=100,
        pret_curent=150.0,
        volum_mediu_zilnic=1_000_000
    )
    print(f"  Cantitate: 100 acțiuni @ $150")
    print(f"  Valoare brută: ${executie['valoare_bruta']:,.2f}")
    print(f"  Costuri totale: ${executie['costuri_totale']:.2f}")
    print(f"  Valoare netă: ${executie['valoare_neta']:,.2f}")

    # Test Metrics
    print("\n[2] Test Risk-Adjusted Metrics")
    print("-" * 40)
    import numpy as np

    # Simulează niște returns
    np.random.seed(42)
    returns = np.random.normal(0.0005, 0.02, 252)  # 1 an de returns zilnice
    equity_curve = INITIAL_CAPITAL * np.cumprod(1 + returns)

    metrics = RiskAdjustedMetrics()
    sharpe = metrics.sharpe_ratio(returns)
    sortino = metrics.sortino_ratio(returns)
    max_dd = metrics.max_drawdown(equity_curve)

    print(f"  Returns simulate (1 an)")
    print(f"  Sharpe Ratio: {sharpe:.2f}")
    print(f"  Sortino Ratio: {sortino:.2f}")
    print(f"  Max Drawdown: {max_dd:.2%}")

    # Test Composite Score
    print("\n[3] Test Composite Score")
    print("-" * 40)
    scorer = CompositeScoreCalculator()
    scor = scorer.calculeaza_scor_compozit(returns, equity_curve, [])
    print(f"  Scor compozit: {scor:.3f}")

    # Test Crupier
    print("\n[4] Test Crupier")
    print("-" * 40)
    crupier = Crupier()
    stats = crupier.get_statistici_globale()
    print(f"  Jucători activi: {stats['jucatori_activi']}")
    print(f"  Luna curentă: {stats['luna_curenta']}")

    # Configurație joc
    print("\n[5] Configurație Joc")
    print("-" * 40)
    print(f"  Capital inițial: ${INITIAL_CAPITAL:,.0f}")
    print(f"  Durată competiție: {GAME_PARAMETERS.VALIDATION_MONTHS} luni")
    print(f"  Recalibrare: la fiecare {GAME_PARAMETERS.RECALIBRATION_FREQUENCY} luni")
    print(f"  Training: {DATA_SEGMENTS.TRAINING_START} - {DATA_SEGMENTS.TRAINING_END}")
    print(f"  Validation: {DATA_SEGMENTS.VALIDATION_START} - {DATA_SEGMENTS.VALIDATION_END}")
    print(f"  Test: {DATA_SEGMENTS.TEST_START} - {DATA_SEGMENTS.TEST_END}")

    print("\n" + "=" * 80)
    print("DEMO COMPLET - Toate componentele funcționează!")
    print("=" * 80)


def run_mini_game():
    """Rulează un mini-joc demonstrativ cu 3 jucători."""
    print("\n" + "=" * 80)
    print("MINI-JOC DEMONSTRATIV")
    print("=" * 80)

    import numpy as np

    from game.engine import GameEngine
    from players.random_forest_player import RandomForestPlayer
    from players.genetic_player import GeneticPlayer
    from data.loader import load_game_data

    print("\n[1] Încărcare date (mock)...")
    training, validation, test, market_data = load_game_data(
        symbols=['AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META'],
        use_mock=True
    )
    print(f"    Date încărcate pentru {len(market_data['symbols'])} simboluri")

    print("\n[2] Creare jucători...")
    players = [
        RandomForestPlayer("RF_Player", n_estimators=50),
        GeneticPlayer("GA_Player", population_size=30, generations=50),
        RandomForestPlayer("RF_Player_2", n_estimators=100),
    ]

    for p in players:
        print(f"    - {p.id}: {p.descrie_metoda()[:40]}...")

    print("\n[3] Inițializare game engine...")
    engine = GameEngine(verbose=True)

    for player in players:
        engine.inregistreaza_jucator(player)

    engine.seteaza_date(training, validation, test, market_data)

    print("\n[4] Rulare joc (simulat - 6 luni demo)...")
    print("-" * 40)

    # Simulare simplificată
    engine.faza_pregatire()

    # Rulează doar 6 luni pentru demo
    original_months = 24
    from config import settings
    settings.GAME_PARAMETERS.VALIDATION_MONTHS = 6

    supravietuitori = engine.faza_competitie()

    # Restaurează
    settings.GAME_PARAMETERS.VALIDATION_MONTHS = original_months

    print("\n[5] Rezultate...")
    print("-" * 40)
    rezultate = engine.get_rezultate()

    print(f"    Jucători activi la final: {len(supravietuitori)}")
    print(f"    Eliminări: {len(rezultate['eliminari'])}")

    if supravietuitori:
        print("\n    Supraviețuitori:")
        for s in supravietuitori:
            equity = s.portfolio.valoare_totala()
            print(f"      - {s.id}: ${equity:,.0f}")

    print("\n" + "=" * 80)
    print("MINI-JOC COMPLET!")
    print("=" * 80)


def main():
    """Funcția principală."""
    print_banner()

    if not check_dependencies():
        sys.exit(1)

    print("\nBine ai venit în Trading Game!")
    print("=" * 80)
    print("\nOpțiuni disponibile:")
    print("  1. Rulează demo (testare componente)")
    print("  2. Rulează mini-joc (3 jucători, 6 luni)")
    print("  3. Ieșire")
    print()

    try:
        choice = input("Selectează opțiunea (1-3): ").strip()

        if choice == '1':
            run_demo()
        elif choice == '2':
            run_mini_game()
        elif choice == '3':
            print("\nLa revedere!")
        else:
            print("\nOpțiune invalidă.")

    except KeyboardInterrupt:
        print("\n\nÎntrerupt de utilizator.")
        sys.exit(0)
    except Exception as e:
        print(f"\nEroare: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
