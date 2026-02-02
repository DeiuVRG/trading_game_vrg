"""
Modul pentru calculul costurilor de tranzacționare și constrângerilor de lichiditate.
Implementează costuri realiste: comisioane, spread, slippage, impact piață.
"""

from dataclasses import dataclass
from math import ceil
from typing import Dict, Optional

from config.settings import TRANSACTION_COSTS, LIQUIDITY_CONSTRAINTS


@dataclass
class ExecutionResult:
    """Rezultatul execuției unui ordin."""
    cantitate_executata: float
    pret_executie: float
    costuri_totale: float
    rest_ordine: float = 0.0
    zile_necesare: int = 1
    partial_fill: bool = False


class CosturiRealiste:
    """
    Calculator pentru costuri de tranzacționare realiste.

    Include:
    - Comision fix și procentual
    - Bid-ask spread
    - Slippage de bază
    - Impact piață (crește cu dimensiunea ordinului)
    """

    def __init__(
        self,
        commission_percent: float = TRANSACTION_COSTS.COMMISSION_PERCENT,
        commission_fixed: float = TRANSACTION_COSTS.COMMISSION_FIXED,
        spread_percent: float = TRANSACTION_COSTS.SPREAD_PERCENT,
        slippage_base: float = TRANSACTION_COSTS.SLIPPAGE_BASE,
        market_impact_factor: float = TRANSACTION_COSTS.MARKET_IMPACT_FACTOR
    ):
        self.commission_percent = commission_percent
        self.commission_fixed = commission_fixed
        self.spread_percent = spread_percent
        self.slippage_base = slippage_base
        self.market_impact_factor = market_impact_factor

    def calculeaza_slippage(
        self,
        volum_ordine: float,
        volum_mediu_zilnic: float
    ) -> float:
        """
        Calculează slippage total, inclusiv impact piață.

        Slippage crește cu dimensiunea ordinului relativ la volumul zilnic.

        Args:
            volum_ordine: Numărul de acțiuni din ordin
            volum_mediu_zilnic: Volumul mediu zilnic al acțiunii

        Returns:
            Slippage total ca procent (ex: 0.001 = 0.1%)
        """
        if volum_mediu_zilnic <= 0:
            return self.slippage_base

        # Impact piață crește proporțional cu dimensiunea relativă a ordinului
        impact_piata = (volum_ordine / volum_mediu_zilnic) * self.market_impact_factor
        slippage_total = self.slippage_base + impact_piata

        return slippage_total

    def cost_tranzactie(
        self,
        valoare: float,
        volum_ordine: float,
        volum_mediu_zilnic: float
    ) -> float:
        """
        Calculează costul total al unei tranzacții.

        Args:
            valoare: Valoarea totală a tranzacției în USD
            volum_ordine: Numărul de acțiuni
            volum_mediu_zilnic: Volumul mediu zilnic

        Returns:
            Costul total în USD
        """
        # Calculează slippage
        slippage_total = self.calculeaza_slippage(volum_ordine, volum_mediu_zilnic)

        # Cost variabil = valoare * (comision + spread + slippage)
        cost_variabil = valoare * (
            self.commission_percent +
            self.spread_percent +
            slippage_total
        )

        # Costul total este maximul dintre cost variabil și comisionul fix
        cost_total = max(cost_variabil, self.commission_fixed)

        return cost_total

    def detalii_cost(
        self,
        valoare: float,
        volum_ordine: float,
        volum_mediu_zilnic: float
    ) -> Dict[str, float]:
        """
        Returnează breakdown detaliat al costurilor.

        Returns:
            Dict cu fiecare componentă a costului
        """
        slippage = self.calculeaza_slippage(volum_ordine, volum_mediu_zilnic)

        comision = valoare * self.commission_percent
        spread = valoare * self.spread_percent
        slippage_cost = valoare * slippage

        total = max(comision + spread + slippage_cost, self.commission_fixed)

        return {
            'comision': comision,
            'spread': spread,
            'slippage': slippage_cost,
            'total': total,
            'procent_total': total / valoare if valoare > 0 else 0
        }


class ConstrangeriLichiditate:
    """
    Gestionează constrângerile de lichiditate pentru ordine.

    Previne execuția unor ordine prea mari care ar impacta prețul
    sau ar fi imposibil de executat într-o singură zi.
    """

    def __init__(
        self,
        max_percent_daily_volume: float = LIQUIDITY_CONSTRAINTS.MAX_PERCENT_DAILY_VOLUME,
        price_deterioration_per_day: float = LIQUIDITY_CONSTRAINTS.PRICE_DETERIORATION_PER_DAY
    ):
        self.max_percent_daily_volume = max_percent_daily_volume
        self.price_deterioration_per_day = price_deterioration_per_day

    def calculeaza_cantitate_maxima(self, volum_mediu_zilnic: float) -> float:
        """
        Calculează cantitatea maximă care poate fi executată într-o zi.

        Args:
            volum_mediu_zilnic: Volumul mediu zilnic al acțiunii

        Returns:
            Cantitatea maximă executabilă într-o zi
        """
        return volum_mediu_zilnic * self.max_percent_daily_volume

    def limiteaza_ordine(
        self,
        cantitate_dorita: float,
        volum_mediu_zilnic: float,
        pret_curent: float
    ) -> ExecutionResult:
        """
        Limitează un ordin în funcție de lichiditate.

        Dacă ordinul este prea mare, se execută parțial cu impact asupra prețului.

        Args:
            cantitate_dorita: Cantitatea dorită de acțiuni
            volum_mediu_zilnic: Volumul mediu zilnic
            pret_curent: Prețul curent al acțiunii

        Returns:
            ExecutionResult cu detaliile execuției
        """
        max_cantitate = self.calculeaza_cantitate_maxima(volum_mediu_zilnic)

        if cantitate_dorita <= max_cantitate:
            # Ordinul poate fi executat complet
            return ExecutionResult(
                cantitate_executata=cantitate_dorita,
                pret_executie=pret_curent,
                costuri_totale=0.0,  # Va fi calculat separat
                rest_ordine=0.0,
                zile_necesare=1,
                partial_fill=False
            )
        else:
            # Ordinul trebuie executat parțial
            zile_necesare = ceil(cantitate_dorita / max_cantitate)

            # Prețul se deteriorează cu fiecare zi de execuție
            pret_mediu_deteriorat = pret_curent * (
                1 + self.price_deterioration_per_day * zile_necesare
            )

            return ExecutionResult(
                cantitate_executata=max_cantitate,
                pret_executie=pret_mediu_deteriorat,
                costuri_totale=0.0,  # Va fi calculat separat
                rest_ordine=cantitate_dorita - max_cantitate,
                zile_necesare=zile_necesare,
                partial_fill=True
            )

    def poate_executa_complet(
        self,
        cantitate: float,
        volum_mediu_zilnic: float
    ) -> bool:
        """
        Verifică dacă un ordin poate fi executat complet într-o zi.
        """
        max_cantitate = self.calculeaza_cantitate_maxima(volum_mediu_zilnic)
        return cantitate <= max_cantitate

    def estimeaza_impact_pret(
        self,
        cantitate: float,
        volum_mediu_zilnic: float
    ) -> float:
        """
        Estimează impactul asupra prețului pentru un ordin mare.

        Returns:
            Procentul de deteriorare a prețului (ex: 0.004 = 0.4%)
        """
        if volum_mediu_zilnic <= 0:
            return 0.0

        max_cantitate = self.calculeaza_cantitate_maxima(volum_mediu_zilnic)

        if cantitate <= max_cantitate:
            return 0.0

        zile_necesare = ceil(cantitate / max_cantitate)
        return self.price_deterioration_per_day * zile_necesare


class CostCalculator:
    """
    Calculator integrat pentru toate costurile și constrângerile.
    Combină CosturiRealiste și ConstrangeriLichiditate.
    """

    def __init__(self):
        self.costuri = CosturiRealiste()
        self.lichiditate = ConstrangeriLichiditate()

    def calculeaza_executie_completa(
        self,
        actiune: str,
        cantitate: float,
        pret_curent: float,
        volum_mediu_zilnic: float
    ) -> Dict:
        """
        Calculează toate aspectele unei execuții: lichiditate + costuri.

        Args:
            actiune: 'BUY' sau 'SELL'
            cantitate: Număr de acțiuni
            pret_curent: Preț curent per acțiune
            volum_mediu_zilnic: Volum mediu zilnic

        Returns:
            Dict cu toate detaliile execuției
        """
        # 1. Aplică constrângeri de lichiditate
        executie = self.lichiditate.limiteaza_ordine(
            cantitate, volum_mediu_zilnic, pret_curent
        )

        # 2. Ajustează prețul pentru BUY vs SELL
        if actiune == 'BUY':
            # La cumpărare, plătești mai mult (ask price + slippage)
            pret_efectiv = executie.pret_executie * (1 + self.costuri.spread_percent / 2)
        else:
            # La vânzare, primești mai puțin (bid price - slippage)
            pret_efectiv = executie.pret_executie * (1 - self.costuri.spread_percent / 2)

        # 3. Calculează valoarea tranzacției
        valoare = executie.cantitate_executata * pret_efectiv

        # 4. Calculează costurile
        costuri = self.costuri.cost_tranzactie(
            valoare, executie.cantitate_executata, volum_mediu_zilnic
        )

        # 5. Detalii costuri
        detalii_costuri = self.costuri.detalii_cost(
            valoare, executie.cantitate_executata, volum_mediu_zilnic
        )

        return {
            'actiune': actiune,
            'cantitate_solicitata': cantitate,
            'cantitate_executata': executie.cantitate_executata,
            'pret_executie': pret_efectiv,
            'valoare_bruta': valoare,
            'costuri_totale': costuri,
            'valoare_neta': valoare + costuri if actiune == 'BUY' else valoare - costuri,
            'partial_fill': executie.partial_fill,
            'rest_ordine': executie.rest_ordine,
            'zile_necesare': executie.zile_necesare,
            'detalii_costuri': detalii_costuri
        }
