"""Public legal copy and configuration for PocketQuant.

The operator profile is injected at runtime so private address data never needs
to be committed to the repository. Checkout must remain disabled until every
required public field is present.
"""

from __future__ import annotations

import html
import json
import os
from urllib.parse import urlencode


LEGAL_PROFILE_ENV = "POCKETQUANT_LEGAL_PROFILE"
LEGAL_PAGE_MODES = {"terms", "imprint", "privacy"}
REQUIRED_PROFILE_FIELDS = (
    "legal_name",
    "street",
    "postal_city",
    "country",
    "email",
    "phone",
)


def load_legal_profile(raw: str | None = None) -> dict[str, str]:
    value = os.getenv(LEGAL_PROFILE_ENV, "") if raw is None else raw
    try:
        payload = json.loads(value or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    return {
        str(key): str(item).strip()
        for key, item in payload.items()
        if item is not None
    }


def legal_profile_is_complete(profile: dict[str, str]) -> bool:
    return all(str(profile.get(field, "")).strip() for field in REQUIRED_PROFILE_FIELDS)


def public_legal_urls(base_url: str) -> dict[str, str]:
    base = str(base_url).rstrip("/") + "/"
    return {
        mode: f"{base}?{urlencode({'legal': mode})}"
        for mode in sorted(LEGAL_PAGE_MODES)
    }


def _safe(profile: dict[str, str], key: str) -> str:
    return html.escape(str(profile.get(key, "")).strip())


def _provider_block(profile: dict[str, str]) -> str:
    optional = []
    if profile.get("register"):
        optional.append(f"Registerangabe: {_safe(profile, 'register')}")
    if profile.get("vat_id"):
        optional.append(f"USt-IdNr.: {_safe(profile, 'vat_id')}")
    optional_text = "\n\n".join(optional)
    if optional_text:
        optional_text = f"\n\n{optional_text}"
    return (
        f"{_safe(profile, 'legal_name')}  \n"
        f"{_safe(profile, 'street')}  \n"
        f"{_safe(profile, 'postal_city')}  \n"
        f"{_safe(profile, 'country')}  \n\n"
        f"E-Mail: {_safe(profile, 'email')}  \n"
        f"Telefon: {_safe(profile, 'phone')}"
        f"{optional_text}"
    )


def precontract_markdown(profile: dict[str, str]) -> str:
    return f"""
**Anbieter und Leistungsumfang**

{_provider_block(profile)}

Das Abonnement umfasst den Strategie-Dialog, LiteScript, Research und die LiteScript-Lernumgebung,
Cloud-Speicherung und historische Backtests mit den jeweils im Produkt
ausgewiesenen Krypto-Marktdaten. **Yahoo-Finance-Daten, Live Terminal,
Live Deployment, Anlageberatung, Handelsausführung und eine Erfolgsgarantie
sind nicht enthalten.**

**Preis und Laufzeit**

6,99 € pro Monat einschließlich der im Checkout ausgewiesenen Steuern. Das
Abonnement läuft auf unbestimmte Zeit, wird monatlich im Voraus abgerechnet und
kann jederzeit zum Ende des laufenden Abrechnungszeitraums gekündigt werden.
Vor Abschluss zeigt Stripe Checkout den endgültigen Preis, den Verkäufer bzw.
Merchant of Record und die Zahlungsbedingungen an.

**Widerruf und sofortiger Zugang**

Verbrauchern steht grundsätzlich ein gesetzliches Widerrufsrecht von 14 Tagen
zu. Wenn du den sofortigen Zugang verlangst, beginnt die Leistung vor Ablauf
dieser Frist; bei einem Widerruf kann für die bis dahin erbrachte Leistung ein
anteiliger Betrag anfallen. Einzelheiten stehen in den Nutzungsbedingungen und
der Widerrufsbelehrung.
""".strip()


def terms_markdown(profile: dict[str, str]) -> str:
    effective = _safe(profile, "terms_effective_date") or "26.07.2026"
    dispute = str(
        profile.get("dispute_resolution_participation", "not_willing")
    ).strip()
    dispute_copy = (
        "Wir sind weder bereit noch verpflichtet, an Streitbeilegungsverfahren "
        "vor einer Verbraucherschlichtungsstelle teilzunehmen."
        if dispute != "willing"
        else "Wir sind bereit, an einem Streitbeilegungsverfahren vor einer "
        "Verbraucherschlichtungsstelle teilzunehmen."
    )
    return f"""
# Nutzungsbedingungen und Widerrufsbelehrung

Stand: {effective}

## 1. Anbieter und Geltungsbereich

Diese Bedingungen regeln die Nutzung der Software PocketQuant durch
Verbraucher und Unternehmer. Betreiber und Ansprechpartner für die Software ist:

{_provider_block(profile)}

Für entgeltliche Abonnements werden Verkäufer, Merchant of Record,
Zahlungsbedingungen und anwendbare zusätzliche Bedingungen verbindlich im
Stripe Checkout und auf der Zahlungsbestätigung ausgewiesen. Soweit Stripe
Managed Payments eingesetzt wird, übernimmt Link die Rolle des Merchant of
Record. Bei Widersprüchen zu Zahlungs-, Steuer-, Erstattungs- oder
Kündigungsbedingungen gehen die im Checkout ausgewiesenen Bedingungen vor.

## 2. Leistungsumfang

PocketQuant stellt Werkzeuge bereit, mit denen Nutzer historische Marktdaten
untersuchen, regelbasierte Beschreibungen erstellen und Backtests simulieren
können. Im Abonnement enthalten sind:

- Natural Language Strategy Chat,
- LiteScript und deterministische Backtests,
- Research,
- die LiteScript-Lernumgebung sowie
- Cloud-Speicherung unterstützter Chats und Projekte.

Für Abonnementkonten ist der Marktdatenzugriff auf die im Produkt ausgewiesenen
Krypto-Assets über CoinAPI beschränkt. Yahoo-Finance-Daten sind nicht Teil des
Abonnements.

Das Abonnement umfasst ausdrücklich **kein Live Terminal, keine
Live-Handelsausführung, keine Broker-Anbindung und kein Live Deployment**.
Funktionen können aus Sicherheits-, Wartungs- oder Rechtsgründen zeitweise
eingeschränkt sein.

## 3. Keine Anlageberatung und Grenzen von Simulationen

PocketQuant erbringt keine Anlageberatung, Rechtsberatung oder Steuerberatung,
keine Portfolioverwaltung und keine persönliche Empfehlung zum Kauf oder
Verkauf eines Finanzinstruments. Inhalte sind technische, historische
Simulationen.
Backtests können insbesondere wegen Datenfehlern, Modellannahmen,
Ausführungslogik, Gebühren, Slippage, Liquidität oder Überanpassung falsch oder
irreführend sein. Vergangene Ergebnisse erlauben keine verlässliche Aussage über
künftige Ergebnisse.

Die Software ist nicht dafür bestimmt, Ergebnisse ungeprüft in reale
Finanztransaktionen zu übertragen. Nutzer müssen Daten, Strategiecode,
Ausführungsannahmen und Resultate eigenständig prüfen. PocketQuant darf nicht
als alleinige Grundlage einer realen Anlageentscheidung verwendet werden. Wer
außerhalb der Software reale Finanztransaktionen veranlasst, handelt in eigener
Verantwortung und trägt die damit verbundenen Markt-, Liquiditäts- und
Verlustrisiken. PocketQuant übernimmt keine Garantie für ein bestimmtes
finanzielles Ergebnis oder die Eignung einer Simulation für einen realen Zweck.

## 4. Registrierung und Nutzerkonto

Für den Zugang ist ein Google- oder E-Mail-Konto erforderlich. Nutzer müssen
richtige Angaben machen, Zugangsdaten schützen und unbefugte Nutzung unverzüglich
melden. Konten dürfen nicht übertragen, automatisiert missbraucht oder zur
Umgehung technischer Beschränkungen verwendet werden.

## 5. Vertragsschluss

Die Darstellung des Abonnements ist noch kein bindendes Angebot. Vor der
Bestellung werden Leistungsumfang, Gesamtpreis pro Abrechnungszeitraum,
Vertragslaufzeit und Kündigungsbedingungen angezeigt. Mit dem eindeutig als
zahlungspflichtig gekennzeichneten Checkout-Button gibt der Nutzer seine
Bestellung ab. Der Vertrag kommt mit der Bestätigung durch den im Checkout
genannten Verkäufer zustande. Der Vertragstext und die Zahlungsbestätigung
werden elektronisch bereitgestellt.

## 6. Preis, Abrechnung und Zahlung

Der Grundpreis beträgt **6,99 € pro Monat**. Der endgültige, einschließlich
anwendbarer Steuern geschuldete Betrag wird vor der Bestellung im Checkout
angezeigt. Die Abrechnung erfolgt monatlich im Voraus über Stripe bzw. Link mit
der dort gewählten Zahlungsart. Schlägt eine Zahlung fehl, kann der Zugang bis
zur erfolgreichen Zahlung eingeschränkt werden.

## 7. Laufzeit und Kündigung

Das Abonnement läuft auf unbestimmte Zeit. Es kann jederzeit ohne
Mindestkündigungsfrist zum Ende des laufenden monatlichen
Abrechnungszeitraums gekündigt werden. Bis dahin bleibt der Zugang bestehen;
bereits gezahlte Beträge werden nur erstattet, wenn das Gesetz oder die im
Checkout geltenden Bedingungen dies verlangen.

Die Vertragsverwaltung und Kündigung ist über
[app.link.com](https://app.link.com/) erreichbar. Ist der Zugang dort nicht
möglich, hilft der [Link-Support](https://support.link.com/topics/sold-through-link).

## 8. Widerrufsbelehrung für Verbraucher

### Widerrufsrecht

Du hast das Recht, binnen vierzehn Tagen ohne Angabe von Gründen diesen Vertrag
zu widerrufen. Die Widerrufsfrist beträgt vierzehn Tage ab dem Tag des
Vertragsschlusses.

Um dein Widerrufsrecht auszuüben, musst du den im Checkout genannten
Vertragspartner mittels einer eindeutigen Erklärung über deinen Entschluss
informieren. Nutze dazu die in der Zahlungsbestätigung angegebenen Kontaktdaten
oder den [Link-Support](https://support.link.com/topics/sold-through-link). Zur
Wahrung der Frist reicht es, die Erklärung vor Ablauf der Widerrufsfrist
abzusenden.

### Folgen des Widerrufs

Im Fall eines wirksamen Widerrufs werden empfangene Zahlungen einschließlich
gesetzlich erfasster Lieferkosten unverzüglich und spätestens binnen vierzehn
Tagen ab Eingang der Erklärung zurückgezahlt, soweit keine gesetzliche Ausnahme
greift. Für die Rückzahlung wird grundsätzlich dasselbe Zahlungsmittel
verwendet. Hast du ausdrücklich verlangt, dass die digitale Dienstleistung
während der Widerrufsfrist beginnt, kann der gesetzlich zulässige anteilige
Betrag für bereits erbrachte Leistungen geschuldet sein.

### Muster-Widerrufsformular

Wenn du den Vertrag widerrufen willst, kannst du folgenden Text an den im
Checkout genannten Vertragspartner senden:

> Hiermit widerrufe ich den von mir abgeschlossenen Vertrag über das
> PocketQuant-Abonnement. Bestellt am: [Datum]. Name: [Name].
> E-Mail des Nutzerkontos: [E-Mail]. Anschrift: [Anschrift].
> Datum: [Datum].

## 9. Verfügbarkeit, Wartung und Änderungen

Ein jederzeit unterbrechungsfreier Betrieb wird nicht geschuldet. Geplante
Wartung, Störungen von Daten-, Cloud-, KI- oder Zahlungsanbietern und notwendige
Sicherheitsmaßnahmen können die Verfügbarkeit beeinflussen. Gesetzlich
erforderliche Aktualisierungen werden bereitgestellt. Wesentliche Änderungen
der digitalen Leistung erfolgen nur unter den gesetzlichen Voraussetzungen;
zwingende Verbraucherrechte bleiben unberührt.

## 10. Mängelrechte

Für digitale Produkte gelten die gesetzlichen Rechte bei Mängeln,
einschließlich der Rechte auf Herstellung des vertragsgemäßen Zustands,
Minderung, Vertragsbeendigung und Schadensersatz, soweit deren Voraussetzungen
vorliegen. Diese Rechte werden durch diese Bedingungen nicht eingeschränkt.

## 11. Nutzungsrechte und zulässige Verwendung

Nutzer erhalten für die Vertragsdauer ein einfaches, nicht übertragbares Recht,
PocketQuant für eigene rechtmäßige Zwecke zu verwenden. Unzulässig sind
insbesondere das Umgehen von Zugangssperren, Angriffe auf den Dienst,
rechtswidrige Inhalte sowie die Weitergabe oder kommerzielle Vervielfältigung
proprietärer Softwarebestandteile. Rechte an eigenen Strategiebeschreibungen
verbleiben beim Nutzer, soweit keine Rechte Dritter entgegenstehen.

## 12. Gesetzliche Haftung

Für die Haftung gelten die gesetzlichen Vorschriften. Die in Ziffer 3
beschriebenen Grenzen des Vertragsgegenstands, die Pflicht zur eigenständigen
Prüfung und der rein technische Simulationszweck bleiben dabei maßgeblich.
Zwingende gesetzliche Haftung und gesetzliche Mängelrechte werden durch diese
Nutzungsbedingungen nicht ausgeschlossen.

## 13. Datenschutz

Informationen zur Verarbeitung personenbezogener Daten stehen in der
Datenschutzerklärung. Für Stripe- und Link-Zahlungsdienste gelten zusätzlich
deren Datenschutzhinweise.

## 14. Schlussbestimmungen

Es gilt deutsches Recht unter Ausschluss des UN-Kaufrechts. Bei Verbrauchern
gilt diese Rechtswahl nur, soweit sie den Schutz zwingender Vorschriften des
Staates ihres gewöhnlichen Aufenthalts nicht entzieht. Ist eine einzelne
Bestimmung unwirksam, bleiben die übrigen Bestimmungen wirksam; an ihre Stelle
tritt das Gesetz.

## 15. Verbraucherstreitbeilegung

{dispute_copy}

Die frühere EU-Plattform zur Online-Streitbeilegung ist eingestellt und wird
daher nicht verlinkt.
""".strip()


def imprint_markdown(profile: dict[str, str]) -> str:
    dispute = str(
        profile.get("dispute_resolution_participation", "not_willing")
    ).strip()
    dispute_copy = (
        "Wir sind weder bereit noch verpflichtet, an Streitbeilegungsverfahren "
        "vor einer Verbraucherschlichtungsstelle teilzunehmen."
        if dispute != "willing"
        else "Wir sind bereit, an einem Streitbeilegungsverfahren vor einer "
        "Verbraucherschlichtungsstelle teilzunehmen."
    )
    return f"""
# Impressum

Angaben gemäß § 5 Digitale-Dienste-Gesetz (DDG)

{_provider_block(profile)}

## Verbraucherstreitbeilegung

{dispute_copy}

## Inhaltlicher Hinweis

PocketQuant ist eine technische Software für historische Forschung und
Simulation. Es werden keine Anlageberatung, keine Finanzportfolioverwaltung und
keine persönliche Empfehlung erbracht.
""".strip()


def privacy_markdown(profile: dict[str, str]) -> str:
    effective = _safe(profile, "terms_effective_date") or "26.07.2026"
    return f"""
# Datenschutzerklärung

Stand: {effective}

## 1. Verantwortlicher

{_provider_block(profile)}

## 2. Verarbeitete Daten und Zwecke

Wir verarbeiten Konto- und Profildaten, Login-Informationen, gespeicherte Chats
und Projekte, technische Protokoll- und Sicherheitsdaten sowie Abonnementstatus,
um PocketQuant bereitzustellen, Nutzer zu authentifizieren, Inhalte zwischen
Geräten zu speichern, Missbrauch zu verhindern und gesetzliche Pflichten zu
erfüllen. Zahlungsdaten werden grundsätzlich von Stripe bzw. Link verarbeitet;
PocketQuant erhält Status- und Zuordnungsdaten, aber keine vollständigen
Zahlkartendaten.

## 3. Rechtsgrundlagen

Die Verarbeitung erfolgt je nach Vorgang zur Vertragserfüllung und Durchführung
vorvertraglicher Maßnahmen, zur Erfüllung gesetzlicher Pflichten sowie auf
Grundlage berechtigter Interessen an sicherem, zuverlässigem Betrieb. Wo eine
Einwilligung erforderlich ist, kann sie mit Wirkung für die Zukunft widerrufen
werden.

## 4. Empfänger und Dienste

Zur Bereitstellung können insbesondere Google Cloud und Firebase
(Authentifizierung, Hosting und Speicherung), Stripe und Link (Abonnement und
Zahlung) sowie OpenAI (veranlasste KI-Funktionen) eingesetzt werden. Daten werden
nur im erforderlichen Umfang übermittelt. Bei Übermittlungen in Drittländer
werden die gesetzlich vorgesehenen Schutzmechanismen verwendet.

## 5. Speicherdauer

Daten werden so lange gespeichert, wie das Nutzerkonto oder der Vertrag besteht
und die Daten für die genannten Zwecke benötigt werden. Danach erfolgt die
Löschung oder Anonymisierung, sofern gesetzliche Aufbewahrungspflichten oder die
Geltendmachung und Abwehr von Ansprüchen keine weitere Speicherung erfordern.

## 6. Rechte betroffener Personen

Betroffene Personen haben nach Maßgabe der DSGVO Rechte auf Auskunft,
Berichtigung, Löschung, Einschränkung, Datenübertragbarkeit und Widerspruch.
Einwilligungen können jederzeit widerrufen werden. Zudem besteht ein
Beschwerderecht bei einer Datenschutzaufsichtsbehörde.

## 7. Kontakt

Datenschutzanfragen können an {_safe(profile, 'email')} gerichtet werden.
""".strip()
