import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
import warnings
warnings.filterwarnings('ignore')

@dataclass
class Stock:
    symbol: str
    company_name: str
    sector: str
    current_price: float
    annual_dividend: float
    dividend_frequency: str  # 'quarterly', 'monthly', 'annual', 'semi-annual'
    ex_dividend_date: datetime
    market_cap: float

@dataclass
class DividendPayment:
    symbol: str
    ex_date: datetime
    pay_date: datetime
    amount: float
    dividend_type: str  # 'regular', 'special', 'return_of_capital'

@dataclass
class Portfolio:
    symbol: str
    shares: int
    purchase_price: float
    purchase_date: datetime

@dataclass
class DividendGrowthMetrics:
    symbol: str
    years_of_growth: int
    cagr_5_year: float
    cagr_10_year: float
    average_growth_rate: float
    growth_consistency: float
    is_dividend_aristocrat: bool
    is_dividend_king: bool
    consecutive_increases: int
    total_dividend_increases: int
    projected_future_dividend: float

class DividendCalculator:
    def __init__(self):
        self.stocks: Dict[str, Stock] = {}
        self.dividend_history: List[DividendPayment] = []
        self.portfolio: List[Portfolio] = []
    
    def add_stock(self, stock: Stock):
        self.stocks[stock.symbol] = stock
    
    def add_dividend_payment(self, payment: DividendPayment):
        self.dividend_history.append(payment)
    
    def add_to_portfolio(self, symbol: str, shares: int, purchase_price: float, purchase_date: datetime):
        if symbol not in self.stocks:
            raise ValueError(f"Stock {symbol} not found. Add stock first.")
        
        portfolio_item = Portfolio(symbol, shares, purchase_price, purchase_date)
        self.portfolio.append(portfolio_item)
    
    def calculate_dividend_yield(self, symbol: str) -> float:
        if symbol not in self.stocks:
            raise ValueError(f"Stock {symbol} not found")
        
        stock = self.stocks[symbol]
        if stock.current_price == 0:
            return 0.0
        
        return (stock.annual_dividend / stock.current_price) * 100
    
    def calculate_forward_yield(self, symbol: str, projected_annual_dividend: float) -> float:
        if symbol not in self.stocks:
            raise ValueError(f"Stock {symbol} not found")
        
        stock = self.stocks[symbol]
        if stock.current_price == 0:
            return 0.0
        
        return (projected_annual_dividend / stock.current_price) * 100
    
    def get_dividend_growth_rate(self, symbol: str, years: int = 5) -> float:
        stock_dividends = [d for d in self.dividend_history 
                          if d.symbol == symbol and d.dividend_type == 'regular']
        
        if len(stock_dividends) < 2:
            return 0.0
        
        stock_dividends.sort(key=lambda x: x.ex_date)
        
        yearly_dividends = {}
        for dividend in stock_dividends:
            year = dividend.ex_date.year
            if year not in yearly_dividends:
                yearly_dividends[year] = 0
            yearly_dividends[year] += dividend.amount
        
        years_data = sorted(yearly_dividends.items())
        
        if len(years_data) < 2:
            return 0.0
        
        first_year_dividend = years_data[0][1]
        last_year_dividend = years_data[-1][1]
        num_years = years_data[-1][0] - years_data[0][0]
        
        if first_year_dividend == 0 or num_years == 0:
            return 0.0
        
        growth_rate = ((last_year_dividend / first_year_dividend) ** (1/num_years) - 1) * 100
        return growth_rate
    
    def calculate_portfolio_yield(self) -> Dict:
        if not self.portfolio:
            return {'weighted_yield': 0, 'annual_income': 0, 'total_investment': 0}
        
        total_investment = 0
        total_annual_income = 0
        portfolio_details = []
        
        for holding in self.portfolio:
            stock = self.stocks[holding.symbol]
            investment_value = holding.shares * holding.purchase_price
            annual_income = holding.shares * stock.annual_dividend
            current_value = holding.shares * stock.current_price
            
            total_investment += investment_value
            total_annual_income += annual_income
            
            portfolio_details.append({
                'symbol': holding.symbol,
                'company': stock.company_name,
                'shares': holding.shares,
                'purchase_price': holding.purchase_price,
                'current_price': stock.current_price,
                'investment_value': investment_value,
                'current_value': current_value,
                'annual_dividend_income': annual_income,
                'yield_on_cost': (annual_income / investment_value * 100) if investment_value > 0 else 0,
                'current_yield': self.calculate_dividend_yield(holding.symbol)
            })
        
        weighted_yield = (total_annual_income / total_investment * 100) if total_investment > 0 else 0
        
        return {
            'weighted_yield': weighted_yield,
            'annual_income': total_annual_income,
            'total_investment': total_investment,
            'portfolio_details': portfolio_details
        }
    
    def get_dividend_calendar(self, months_ahead: int = 12) -> pd.DataFrame:
        future_date = datetime.now() + timedelta(days=months_ahead * 30)
        
        calendar_data = []
        for holding in self.portfolio:
            stock = self.stocks[holding.symbol]
            
            if stock.dividend_frequency == 'quarterly':
                frequency_months = 3
            elif stock.dividend_frequency == 'monthly':
                frequency_months = 1
            elif stock.dividend_frequency == 'semi-annual':
                frequency_months = 6
            else:  # annual
                frequency_months = 12
            
            payment_per_period = stock.annual_dividend / (12 / frequency_months)
            current_date = stock.ex_dividend_date
            
            while current_date <= future_date:
                if current_date >= datetime.now():
                    calendar_data.append({
                        'symbol': holding.symbol,
                        'company': stock.company_name,
                        'ex_date': current_date,
                        'estimated_pay_date': current_date + timedelta(days=21),
                        'dividend_per_share': payment_per_period,
                        'shares_owned': holding.shares,
                        'expected_payment': holding.shares * payment_per_period
                    })
                
                current_date += timedelta(days=frequency_months * 30)
        
        if calendar_data:
            df = pd.DataFrame(calendar_data)
            return df.sort_values('ex_date').reset_index(drop=True)
        else:
            return pd.DataFrame()
    
    def analyze_dividend_sustainability(self, symbol: str) -> Dict:
        if symbol not in self.stocks:
            raise ValueError(f"Stock {symbol} not found")
        
        stock = self.stocks[symbol]
        
        payout_ratio_estimate = 0.6
        
        dividend_growth = self.get_dividend_growth_rate(symbol)
        current_yield = self.calculate_dividend_yield(symbol)
        
        sustainability_score = 100
        
        if current_yield > 8:
            sustainability_score -= 20
        elif current_yield > 6:
            sustainability_score -= 10
        
        if payout_ratio_estimate > 0.8:
            sustainability_score -= 25
        elif payout_ratio_estimate > 0.6:
            sustainability_score -= 10
        
        if dividend_growth < 0:
            sustainability_score -= 30
        elif dividend_growth < 3:
            sustainability_score -= 15
        
        sustainability_level = "High" if sustainability_score >= 80 else "Medium" if sustainability_score >= 60 else "Low"
        
        return {
            'sustainability_score': max(0, sustainability_score),
            'sustainability_level': sustainability_level,
            'current_yield': current_yield,
            'dividend_growth_rate': dividend_growth,
            'estimated_payout_ratio': payout_ratio_estimate
        }
    
    def get_sector_analysis(self) -> pd.DataFrame:
        if not self.portfolio:
            return pd.DataFrame()
        
        sector_data = {}
        
        for holding in self.portfolio:
            stock = self.stocks[holding.symbol]
            sector = stock.sector
            
            if sector not in sector_data:
                sector_data[sector] = {
                    'total_investment': 0,
                    'total_income': 0,
                    'stocks': []
                }
            
            investment = holding.shares * holding.purchase_price
            income = holding.shares * stock.annual_dividend
            
            sector_data[sector]['total_investment'] += investment
            sector_data[sector]['total_income'] += income
            sector_data[sector]['stocks'].append(holding.symbol)
        
        sector_summary = []
        for sector, data in sector_data.items():
            avg_yield = (data['total_income'] / data['total_investment'] * 100) if data['total_investment'] > 0 else 0
            sector_summary.append({
                'sector': sector,
                'total_investment': data['total_investment'],
                'annual_income': data['total_income'],
                'average_yield': avg_yield,
                'stock_count': len(data['stocks']),
                'stocks': ', '.join(data['stocks'])
            })
        
        return pd.DataFrame(sector_summary).sort_values('total_investment', ascending=False)

class DividendGrowthAnalyzer:
    def __init__(self, calculator: DividendCalculator):
        self.calculator = calculator
    
    def get_yearly_dividends(self, symbol: str) -> Dict[int, float]:
        stock_dividends = [d for d in self.calculator.dividend_history 
                          if d.symbol == symbol and d.dividend_type == 'regular']
        
        yearly_dividends = {}
        for dividend in stock_dividends:
            year = dividend.ex_date.year
            if year not in yearly_dividends:
                yearly_dividends[year] = 0
            yearly_dividends[year] += dividend.amount
        
        return yearly_dividends
    
    def calculate_cagr(self, symbol: str, years: int) -> float:
        yearly_dividends = self.get_yearly_dividends(symbol)
        years_data = sorted(yearly_dividends.items())
        
        if len(years_data) < years or years < 2:
            return 0.0
        
        relevant_years = years_data[-years:]
        
        if len(relevant_years) < 2:
            return 0.0
        
        first_year_dividend = relevant_years[0][1]
        last_year_dividend = relevant_years[-1][1]
        num_years = relevant_years[-1][0] - relevant_years[0][0]
        
        if first_year_dividend == 0 or num_years == 0:
            return 0.0
        
        cagr = ((last_year_dividend / first_year_dividend) ** (1/num_years) - 1) * 100
        return cagr
    
    def calculate_growth_consistency(self, symbol: str) -> float:
        yearly_dividends = self.get_yearly_dividends(symbol)
        years_data = sorted(yearly_dividends.items())
        
        if len(years_data) < 3:
            return 0.0
        
        growth_rates = []
        for i in range(1, len(years_data)):
            prev_dividend = years_data[i-1][1]
            curr_dividend = years_data[i][1]
            
            if prev_dividend > 0:
                growth_rate = ((curr_dividend / prev_dividend) - 1) * 100
                growth_rates.append(growth_rate)
        
        if not growth_rates:
            return 0.0
        
        avg_growth = np.mean(growth_rates)
        std_growth = np.std(growth_rates)
        
        if std_growth == 0:
            return 100.0
        
        consistency_score = max(0, 100 - (std_growth / max(abs(avg_growth), 1)) * 20)
        return consistency_score
    
    def count_consecutive_increases(self, symbol: str) -> int:
        yearly_dividends = self.get_yearly_dividends(symbol)
        years_data = sorted(yearly_dividends.items(), reverse=True)
        
        if len(years_data) < 2:
            return 0
        
        consecutive_increases = 0
        for i in range(1, len(years_data)):
            prev_year_dividend = years_data[i-1][1]
            curr_year_dividend = years_data[i][1]
            
            if prev_year_dividend > curr_year_dividend:
                consecutive_increases += 1
            else:
                break
        
        return consecutive_increases
    
    def count_total_increases(self, symbol: str) -> int:
        yearly_dividends = self.get_yearly_dividends(symbol)
        years_data = sorted(yearly_dividends.items())
        
        if len(years_data) < 2:
            return 0
        
        increases = 0
        for i in range(1, len(years_data)):
            prev_dividend = years_data[i-1][1]
            curr_dividend = years_data[i][1]
            
            if curr_dividend > prev_dividend:
                increases += 1
        
        return increases
    
    def is_dividend_aristocrat(self, symbol: str) -> bool:
        return self.count_consecutive_increases(symbol) >= 25
    
    def is_dividend_king(self, symbol: str) -> bool:
        return self.count_consecutive_increases(symbol) >= 50
    
    def project_future_dividend(self, symbol: str, years_ahead: int = 5) -> float:
        stock = self.calculator.stocks.get(symbol)
        if not stock:
            return 0.0
        
        current_dividend = stock.annual_dividend
        cagr_5_year = self.calculate_cagr(symbol, 5)
        
        if cagr_5_year <= 0:
            return current_dividend
        
        projected_dividend = current_dividend * ((1 + cagr_5_year/100) ** years_ahead)
        return projected_dividend
    
    def analyze_dividend_growth(self, symbol: str) -> DividendGrowthMetrics:
        if symbol not in self.calculator.stocks:
            raise ValueError(f"Stock {symbol} not found")
        
        yearly_dividends = self.get_yearly_dividends(symbol)
        years_of_data = len(yearly_dividends)
        
        cagr_5_year = self.calculate_cagr(symbol, 5)
        cagr_10_year = self.calculate_cagr(symbol, 10)
        average_growth = self.calculator.get_dividend_growth_rate(symbol)
        consistency = self.calculate_growth_consistency(symbol)
        consecutive_increases = self.count_consecutive_increases(symbol)
        total_increases = self.count_total_increases(symbol)
        is_aristocrat = self.is_dividend_aristocrat(symbol)
        is_king = self.is_dividend_king(symbol)
        projected_dividend = self.project_future_dividend(symbol)
        
        return DividendGrowthMetrics(
            symbol=symbol,
            years_of_growth=years_of_data,
            cagr_5_year=cagr_5_year,
            cagr_10_year=cagr_10_year,
            average_growth_rate=average_growth,
            growth_consistency=consistency,
            is_dividend_aristocrat=is_aristocrat,
            is_dividend_king=is_king,
            consecutive_increases=consecutive_increases,
            total_dividend_increases=total_increases,
            projected_future_dividend=projected_dividend
        )
    
    def get_portfolio_growth_analysis(self) -> pd.DataFrame:
        growth_data = []
        
        for holding in self.calculator.portfolio:
            try:
                metrics = self.analyze_dividend_growth(holding.symbol)
                stock = self.calculator.stocks[holding.symbol]
                
                growth_data.append({
                    'symbol': metrics.symbol,
                    'company': stock.company_name,
                    'sector': stock.sector,
                    'current_dividend': stock.annual_dividend,
                    'cagr_5_year': metrics.cagr_5_year,
                    'cagr_10_year': metrics.cagr_10_year,
                    'growth_consistency': metrics.growth_consistency,
                    'consecutive_increases': metrics.consecutive_increases,
                    'is_aristocrat': metrics.is_dividend_aristocrat,
                    'is_king': metrics.is_dividend_king,
                    'projected_5_year_dividend': metrics.projected_future_dividend,
                    'projected_yield_on_cost': (metrics.projected_future_dividend / holding.purchase_price * 100) if holding.purchase_price > 0 else 0
                })
            except Exception as e:
                continue
        
        return pd.DataFrame(growth_data)
    
    def get_aristocrats_and_kings(self) -> Dict:
        aristocrats = []
        kings = []
        
        for symbol in self.calculator.stocks.keys():
            try:
                metrics = self.analyze_dividend_growth(symbol)
                stock = self.calculator.stocks[symbol]
                
                if metrics.is_dividend_king:
                    kings.append({
                        'symbol': symbol,
                        'company': stock.company_name,
                        'consecutive_increases': metrics.consecutive_increases,
                        'current_yield': self.calculator.calculate_dividend_yield(symbol)
                    })
                elif metrics.is_dividend_aristocrat:
                    aristocrats.append({
                        'symbol': symbol,
                        'company': stock.company_name,
                        'consecutive_increases': metrics.consecutive_increases,
                        'current_yield': self.calculator.calculate_dividend_yield(symbol)
                    })
            except Exception:
                continue
        
        return {
            'dividend_aristocrats': sorted(aristocrats, key=lambda x: x['consecutive_increases'], reverse=True),
            'dividend_kings': sorted(kings, key=lambda x: x['consecutive_increases'], reverse=True)
        }
    
    def calculate_portfolio_growth_potential(self) -> Dict:
        if not self.calculator.portfolio:
            return {}
        
        total_current_income = 0
        total_projected_5_year_income = 0
        total_investment = 0
        
        for holding in self.calculator.portfolio:
            try:
                stock = self.calculator.stocks[holding.symbol]
                metrics = self.analyze_dividend_growth(holding.symbol)
                
                current_income = holding.shares * stock.annual_dividend
                projected_income = holding.shares * metrics.projected_future_dividend
                investment = holding.shares * holding.purchase_price
                
                total_current_income += current_income
                total_projected_5_year_income += projected_income
                total_investment += investment
                
            except Exception:
                continue
        
        if total_current_income == 0:
            return {}
        
        income_growth_rate = ((total_projected_5_year_income / total_current_income) ** (1/5) - 1) * 100 if total_current_income > 0 else 0
        
        return {
            'current_annual_income': total_current_income,
            'projected_5_year_income': total_projected_5_year_income,
            'income_growth_cagr': income_growth_rate,
            'current_yield_on_cost': (total_current_income / total_investment * 100) if total_investment > 0 else 0,
            'projected_yield_on_cost': (total_projected_5_year_income / total_investment * 100) if total_investment > 0 else 0
        }

def create_sample_data(calculator: DividendCalculator):
    sample_stocks = [
        Stock("AAPL", "Apple Inc.", "Technology", 175.50, 0.96, "quarterly", 
              datetime(2024, 11, 8), 2800000000000),
        Stock("MSFT", "Microsoft Corp.", "Technology", 380.00, 3.00, "quarterly", 
              datetime(2024, 11, 15), 2850000000000),
        Stock("JNJ", "Johnson & Johnson", "Healthcare", 162.50, 4.76, "quarterly", 
              datetime(2024, 11, 25), 430000000000),
        Stock("KO", "Coca-Cola Co.", "Consumer Goods", 58.75, 1.84, "quarterly", 
              datetime(2024, 12, 12), 253000000000),
        Stock("PG", "Procter & Gamble", "Consumer Goods", 155.20, 3.65, "quarterly", 
              datetime(2024, 11, 18), 370000000000),
        Stock("VZ", "Verizon Communications", "Telecommunications", 40.85, 2.61, "quarterly", 
              datetime(2024, 10, 8), 171000000000),
        Stock("T", "AT&T Inc.", "Telecommunications", 19.25, 1.11, "quarterly", 
              datetime(2024, 10, 10), 137000000000),
        Stock("XOM", "Exxon Mobil Corp.", "Energy", 118.50, 3.64, "quarterly", 
              datetime(2024, 11, 12), 460000000000),
        Stock("CVX", "Chevron Corp.", "Energy", 161.25, 6.04, "quarterly", 
              datetime(2024, 11, 15), 295000000000),
        Stock("JPM", "JPMorgan Chase", "Financial", 210.75, 4.60, "quarterly", 
              datetime(2024, 10, 4), 615000000000),
        Stock("WMT", "Walmart Inc.", "Consumer Goods", 165.80, 2.28, "quarterly", 
              datetime(2024, 12, 8), 540000000000),
        Stock("O", "Realty Income Corp.", "Real Estate", 55.30, 3.11, "monthly", 
              datetime(2024, 11, 30), 42000000000)
    ]
    
    for stock in sample_stocks:
        calculator.add_stock(stock)
    
    sample_portfolio = [
        ("AAPL", 100, 150.00, datetime(2023, 1, 15)),
        ("MSFT", 50, 320.00, datetime(2023, 3, 10)),
        ("JNJ", 75, 175.00, datetime(2022, 6, 20)),
        ("KO", 200, 55.00, datetime(2022, 8, 5)),
        ("PG", 60, 140.00, datetime(2023, 2, 14)),
        ("VZ", 150, 45.00, datetime(2022, 9, 12)),
        ("CVX", 40, 145.00, datetime(2023, 5, 8)),
        ("JPM", 30, 180.00, datetime(2023, 7, 22)),
        ("O", 100, 60.00, datetime(2022, 11, 3))
    ]
    
    for symbol, shares, price, date in sample_portfolio:
        calculator.add_to_portfolio(symbol, shares, price, date)
    
    sample_dividend_history = [
        # Apple - 10 years of dividend history (growing)
        ("AAPL", datetime(2015, 2, 5), datetime(2015, 2, 12), 0.13, "regular"),
        ("AAPL", datetime(2015, 5, 7), datetime(2015, 5, 14), 0.13, "regular"),
        ("AAPL", datetime(2015, 8, 6), datetime(2015, 8, 13), 0.13, "regular"),
        ("AAPL", datetime(2015, 11, 5), datetime(2015, 11, 12), 0.13, "regular"),
        
        ("AAPL", datetime(2016, 2, 4), datetime(2016, 2, 11), 0.13, "regular"),
        ("AAPL", datetime(2016, 5, 5), datetime(2016, 5, 12), 0.14, "regular"),
        ("AAPL", datetime(2016, 8, 4), datetime(2016, 8, 11), 0.14, "regular"),
        ("AAPL", datetime(2016, 11, 3), datetime(2016, 11, 10), 0.14, "regular"),
        
        ("AAPL", datetime(2017, 2, 9), datetime(2017, 2, 16), 0.14, "regular"),
        ("AAPL", datetime(2017, 5, 11), datetime(2017, 5, 18), 0.15, "regular"),
        ("AAPL", datetime(2017, 8, 10), datetime(2017, 8, 17), 0.15, "regular"),
        ("AAPL", datetime(2017, 11, 9), datetime(2017, 11, 16), 0.15, "regular"),
        
        ("AAPL", datetime(2018, 2, 9), datetime(2018, 2, 15), 0.16, "regular"),
        ("AAPL", datetime(2018, 5, 11), datetime(2018, 5, 17), 0.18, "regular"),
        ("AAPL", datetime(2018, 8, 9), datetime(2018, 8, 16), 0.18, "regular"),
        ("AAPL", datetime(2018, 11, 8), datetime(2018, 11, 15), 0.18, "regular"),
        
        ("AAPL", datetime(2019, 2, 8), datetime(2019, 2, 14), 0.18, "regular"),
        ("AAPL", datetime(2019, 5, 10), datetime(2019, 5, 16), 0.19, "regular"),
        ("AAPL", datetime(2019, 8, 9), datetime(2019, 8, 15), 0.19, "regular"),
        ("AAPL", datetime(2019, 11, 7), datetime(2019, 11, 14), 0.19, "regular"),
        
        ("AAPL", datetime(2020, 2, 7), datetime(2020, 2, 13), 0.19, "regular"),
        ("AAPL", datetime(2020, 5, 8), datetime(2020, 5, 14), 0.21, "regular"),
        ("AAPL", datetime(2020, 8, 7), datetime(2020, 8, 13), 0.21, "regular"),
        ("AAPL", datetime(2020, 11, 6), datetime(2020, 11, 12), 0.21, "regular"),
        
        ("AAPL", datetime(2021, 2, 5), datetime(2021, 2, 11), 0.21, "regular"),
        ("AAPL", datetime(2021, 5, 7), datetime(2021, 5, 13), 0.22, "regular"),
        ("AAPL", datetime(2021, 8, 6), datetime(2021, 8, 12), 0.22, "regular"),
        ("AAPL", datetime(2021, 11, 5), datetime(2021, 11, 11), 0.22, "regular"),
        
        ("AAPL", datetime(2022, 2, 4), datetime(2022, 2, 10), 0.22, "regular"),
        ("AAPL", datetime(2022, 5, 6), datetime(2022, 5, 12), 0.23, "regular"),
        ("AAPL", datetime(2022, 8, 5), datetime(2022, 8, 11), 0.23, "regular"),
        ("AAPL", datetime(2022, 11, 4), datetime(2022, 11, 10), 0.23, "regular"),
        
        ("AAPL", datetime(2023, 2, 10), datetime(2023, 2, 16), 0.23, "regular"),
        ("AAPL", datetime(2023, 5, 12), datetime(2023, 5, 18), 0.24, "regular"),
        ("AAPL", datetime(2023, 8, 11), datetime(2023, 8, 17), 0.24, "regular"),
        ("AAPL", datetime(2023, 11, 10), datetime(2023, 11, 16), 0.24, "regular"),
        
        ("AAPL", datetime(2024, 2, 9), datetime(2024, 2, 15), 0.24, "regular"),
        ("AAPL", datetime(2024, 5, 10), datetime(2024, 5, 16), 0.24, "regular"),
        ("AAPL", datetime(2024, 8, 9), datetime(2024, 8, 15), 0.24, "regular"),
        ("AAPL", datetime(2024, 11, 8), datetime(2024, 11, 14), 0.24, "regular"),
        
        # J&J - Dividend aristocrat with 30+ years of growth
        ("JNJ", datetime(2015, 2, 24), datetime(2015, 3, 10), 0.75, "regular"),
        ("JNJ", datetime(2015, 5, 26), datetime(2015, 6, 9), 0.75, "regular"),
        ("JNJ", datetime(2015, 8, 25), datetime(2015, 9, 8), 0.75, "regular"),
        ("JNJ", datetime(2015, 11, 24), datetime(2015, 12, 8), 0.75, "regular"),
        
        ("JNJ", datetime(2016, 2, 23), datetime(2016, 3, 8), 0.80, "regular"),
        ("JNJ", datetime(2016, 5, 24), datetime(2016, 6, 7), 0.80, "regular"),
        ("JNJ", datetime(2016, 8, 23), datetime(2016, 9, 6), 0.80, "regular"),
        ("JNJ", datetime(2016, 11, 22), datetime(2016, 12, 6), 0.80, "regular"),
        
        ("JNJ", datetime(2017, 2, 21), datetime(2017, 3, 7), 0.84, "regular"),
        ("JNJ", datetime(2017, 5, 23), datetime(2017, 6, 6), 0.84, "regular"),
        ("JNJ", datetime(2017, 8, 22), datetime(2017, 9, 5), 0.84, "regular"),
        ("JNJ", datetime(2017, 11, 21), datetime(2017, 12, 5), 0.84, "regular"),
        
        ("JNJ", datetime(2018, 2, 20), datetime(2018, 3, 6), 0.90, "regular"),
        ("JNJ", datetime(2018, 5, 22), datetime(2018, 6, 5), 0.90, "regular"),
        ("JNJ", datetime(2018, 8, 21), datetime(2018, 9, 4), 0.90, "regular"),
        ("JNJ", datetime(2018, 11, 20), datetime(2018, 12, 4), 0.90, "regular"),
        
        ("JNJ", datetime(2019, 2, 19), datetime(2019, 3, 5), 0.95, "regular"),
        ("JNJ", datetime(2019, 5, 21), datetime(2019, 6, 4), 0.95, "regular"),
        ("JNJ", datetime(2019, 8, 20), datetime(2019, 9, 3), 0.95, "regular"),
        ("JNJ", datetime(2019, 11, 19), datetime(2019, 12, 3), 0.95, "regular"),
        
        ("JNJ", datetime(2020, 2, 18), datetime(2020, 3, 3), 1.01, "regular"),
        ("JNJ", datetime(2020, 5, 19), datetime(2020, 6, 2), 1.01, "regular"),
        ("JNJ", datetime(2020, 8, 18), datetime(2020, 9, 1), 1.01, "regular"),
        ("JNJ", datetime(2020, 11, 17), datetime(2020, 12, 1), 1.01, "regular"),
        
        ("JNJ", datetime(2021, 2, 23), datetime(2021, 3, 9), 1.06, "regular"),
        ("JNJ", datetime(2021, 5, 25), datetime(2021, 6, 8), 1.06, "regular"),
        ("JNJ", datetime(2021, 8, 24), datetime(2021, 9, 7), 1.06, "regular"),
        ("JNJ", datetime(2021, 11, 23), datetime(2021, 12, 7), 1.06, "regular"),
        
        ("JNJ", datetime(2022, 2, 22), datetime(2022, 3, 8), 1.06, "regular"),
        ("JNJ", datetime(2022, 5, 24), datetime(2022, 6, 7), 1.13, "regular"),
        ("JNJ", datetime(2022, 8, 23), datetime(2022, 9, 6), 1.13, "regular"),
        ("JNJ", datetime(2022, 11, 22), datetime(2022, 12, 6), 1.13, "regular"),
        
        ("JNJ", datetime(2023, 2, 27), datetime(2023, 3, 7), 1.13, "regular"),
        ("JNJ", datetime(2023, 5, 22), datetime(2023, 6, 6), 1.19, "regular"),
        ("JNJ", datetime(2023, 8, 28), datetime(2023, 9, 5), 1.19, "regular"),
        ("JNJ", datetime(2023, 11, 27), datetime(2023, 12, 5), 1.19, "regular"),
        
        ("JNJ", datetime(2024, 2, 26), datetime(2024, 3, 5), 1.19, "regular"),
        ("JNJ", datetime(2024, 5, 27), datetime(2024, 6, 4), 1.19, "regular"),
        ("JNJ", datetime(2024, 8, 26), datetime(2024, 9, 3), 1.19, "regular"),
        ("JNJ", datetime(2024, 11, 25), datetime(2024, 12, 3), 1.19, "regular"),
        
        # Coca-Cola - Dividend king with 60+ years of growth
        ("KO", datetime(2015, 3, 13), datetime(2015, 4, 1), 0.33, "regular"),
        ("KO", datetime(2015, 6, 12), datetime(2015, 7, 1), 0.33, "regular"),
        ("KO", datetime(2015, 9, 11), datetime(2015, 10, 1), 0.33, "regular"),
        ("KO", datetime(2015, 12, 11), datetime(2016, 1, 1), 0.33, "regular"),
        
        ("KO", datetime(2016, 3, 11), datetime(2016, 4, 1), 0.37, "regular"),
        ("KO", datetime(2016, 6, 10), datetime(2016, 7, 1), 0.37, "regular"),
        ("KO", datetime(2016, 9, 9), datetime(2016, 10, 3), 0.37, "regular"),
        ("KO", datetime(2016, 12, 9), datetime(2017, 1, 2), 0.37, "regular"),
        
        ("KO", datetime(2017, 3, 15), datetime(2017, 4, 3), 0.37, "regular"),
        ("KO", datetime(2017, 6, 15), datetime(2017, 7, 3), 0.39, "regular"),
        ("KO", datetime(2017, 9, 15), datetime(2017, 10, 2), 0.39, "regular"),
        ("KO", datetime(2017, 12, 15), datetime(2018, 1, 2), 0.39, "regular"),
        
        ("KO", datetime(2018, 3, 15), datetime(2018, 4, 2), 0.39, "regular"),
        ("KO", datetime(2018, 6, 15), datetime(2018, 7, 2), 0.40, "regular"),
        ("KO", datetime(2018, 9, 14), datetime(2018, 10, 1), 0.40, "regular"),
        ("KO", datetime(2018, 12, 14), datetime(2019, 1, 2), 0.40, "regular"),
        
        ("KO", datetime(2019, 3, 15), datetime(2019, 4, 1), 0.40, "regular"),
        ("KO", datetime(2019, 6, 14), datetime(2019, 7, 1), 0.40, "regular"),
        ("KO", datetime(2019, 9, 13), datetime(2019, 10, 1), 0.40, "regular"),
        ("KO", datetime(2019, 12, 13), datetime(2020, 1, 2), 0.40, "regular"),
        
        ("KO", datetime(2020, 3, 13), datetime(2020, 4, 1), 0.41, "regular"),
        ("KO", datetime(2020, 6, 12), datetime(2020, 7, 1), 0.41, "regular"),
        ("KO", datetime(2020, 9, 11), datetime(2020, 10, 1), 0.41, "regular"),
        ("KO", datetime(2020, 12, 11), datetime(2021, 1, 1), 0.41, "regular"),
        
        ("KO", datetime(2021, 3, 12), datetime(2021, 4, 1), 0.42, "regular"),
        ("KO", datetime(2021, 6, 11), datetime(2021, 7, 1), 0.42, "regular"),
        ("KO", datetime(2021, 9, 10), datetime(2021, 10, 1), 0.42, "regular"),
        ("KO", datetime(2021, 12, 10), datetime(2022, 1, 3), 0.42, "regular"),
        
        ("KO", datetime(2022, 3, 11), datetime(2022, 4, 1), 0.44, "regular"),
        ("KO", datetime(2022, 6, 10), datetime(2022, 7, 1), 0.44, "regular"),
        ("KO", datetime(2022, 9, 9), datetime(2022, 10, 3), 0.44, "regular"),
        ("KO", datetime(2022, 12, 9), datetime(2023, 1, 2), 0.44, "regular"),
        
        ("KO", datetime(2023, 3, 15), datetime(2023, 4, 3), 0.44, "regular"),
        ("KO", datetime(2023, 6, 15), datetime(2023, 7, 3), 0.46, "regular"),
        ("KO", datetime(2023, 9, 15), datetime(2023, 10, 2), 0.46, "regular"),
        ("KO", datetime(2023, 12, 15), datetime(2024, 1, 2), 0.46, "regular"),
        
        ("KO", datetime(2024, 3, 15), datetime(2024, 4, 1), 0.46, "regular"),
        ("KO", datetime(2024, 6, 14), datetime(2024, 7, 1), 0.46, "regular"),
        ("KO", datetime(2024, 9, 13), datetime(2024, 10, 1), 0.46, "regular"),
        ("KO", datetime(2024, 12, 12), datetime(2025, 1, 2), 0.46, "regular"),
        
        # Chevron - Growing dividends
        ("CVX", datetime(2020, 2, 13), datetime(2020, 3, 10), 1.29, "regular"),
        ("CVX", datetime(2020, 5, 14), datetime(2020, 6, 10), 1.29, "regular"),
        ("CVX", datetime(2020, 8, 13), datetime(2020, 9, 10), 1.29, "regular"),
        ("CVX", datetime(2020, 11, 12), datetime(2020, 12, 10), 1.29, "regular"),
        
        ("CVX", datetime(2021, 2, 11), datetime(2021, 3, 10), 1.29, "regular"),
        ("CVX", datetime(2021, 5, 13), datetime(2021, 6, 10), 1.34, "regular"),
        ("CVX", datetime(2021, 8, 12), datetime(2021, 9, 10), 1.34, "regular"),
        ("CVX", datetime(2021, 11, 11), datetime(2021, 12, 10), 1.34, "regular"),
        
        ("CVX", datetime(2022, 2, 10), datetime(2022, 3, 10), 1.42, "regular"),
        ("CVX", datetime(2022, 5, 12), datetime(2022, 6, 10), 1.42, "regular"),
        ("CVX", datetime(2022, 8, 11), datetime(2022, 9, 9), 1.42, "regular"),
        ("CVX", datetime(2022, 11, 10), datetime(2022, 12, 9), 1.42, "regular"),
        
        ("CVX", datetime(2023, 2, 16), datetime(2023, 3, 10), 1.42, "regular"),
        ("CVX", datetime(2023, 5, 18), datetime(2023, 6, 12), 1.51, "regular"),
        ("CVX", datetime(2023, 8, 17), datetime(2023, 9, 11), 1.51, "regular"),
        ("CVX", datetime(2023, 11, 16), datetime(2023, 12, 11), 1.51, "regular"),
        
        ("CVX", datetime(2024, 2, 15), datetime(2024, 3, 11), 1.51, "regular"),
        ("CVX", datetime(2024, 5, 16), datetime(2024, 6, 10), 1.51, "regular"),
        ("CVX", datetime(2024, 8, 15), datetime(2024, 9, 9), 1.51, "regular"),
        ("CVX", datetime(2024, 11, 15), datetime(2024, 12, 9), 1.51, "regular"),
    ]
    
    for symbol, ex_date, pay_date, amount, div_type in sample_dividend_history:
        payment = DividendPayment(symbol, ex_date, pay_date, amount, div_type)
        calculator.add_dividend_payment(payment)

def create_visualizations(calculator: DividendCalculator):
    portfolio_analysis = calculator.calculate_portfolio_yield()
    
    if not portfolio_analysis['portfolio_details']:
        print("No portfolio data available for visualization")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    portfolio_df = pd.DataFrame(portfolio_analysis['portfolio_details'])
    
    axes[0, 0].bar(portfolio_df['symbol'], portfolio_df['current_yield'], 
                   color='skyblue', alpha=0.7)
    axes[0, 0].set_title('Current Dividend Yield by Stock')
    axes[0, 0].set_ylabel('Yield (%)')
    axes[0, 0].tick_params(axis='x', rotation=45)
    
    axes[0, 1].bar(portfolio_df['symbol'], portfolio_df['yield_on_cost'], 
                   color='lightgreen', alpha=0.7)
    axes[0, 1].set_title('Yield on Cost by Stock')
    axes[0, 1].set_ylabel('Yield on Cost (%)')
    axes[0, 1].tick_params(axis='x', rotation=45)
    
    sector_analysis = calculator.get_sector_analysis()
    if not sector_analysis.empty:
        axes[1, 0].pie(sector_analysis['total_investment'], 
                       labels=sector_analysis['sector'], autopct='%1.1f%%')
        axes[1, 0].set_title('Portfolio Allocation by Sector')
    
    monthly_income = []
    months = []
    calendar = calculator.get_dividend_calendar(12)
    
    if not calendar.empty:
        monthly_summary = calendar.groupby(calendar['ex_date'].dt.to_period('M'))['expected_payment'].sum()
        months = [str(m) for m in monthly_summary.index]
        monthly_income = monthly_summary.values
    
    if len(monthly_income) > 0:
        axes[1, 1].bar(range(len(months)), monthly_income, color='orange', alpha=0.7)
        axes[1, 1].set_title('Expected Monthly Dividend Income')
        axes[1, 1].set_ylabel('Income ($)')
        axes[1, 1].set_xlabel('Month')
        axes[1, 1].set_xticks(range(len(months)))
        axes[1, 1].set_xticklabels(months, rotation=45)
    
    plt.tight_layout()
    plt.savefig('dividend_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

def create_growth_visualizations(calculator: DividendCalculator, growth_analyzer: DividendGrowthAnalyzer):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    growth_df = growth_analyzer.get_portfolio_growth_analysis()
    
    if not growth_df.empty:
        axes[0, 0].bar(growth_df['symbol'], growth_df['cagr_5_year'], 
                       color='green', alpha=0.7)
        axes[0, 0].set_title('5-Year Dividend Growth Rate (CAGR)')
        axes[0, 0].set_ylabel('CAGR (%)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        axes[0, 0].axhline(y=0, color='red', linestyle='--', alpha=0.5)
        
        x_pos = range(len(growth_df))
        axes[0, 1].bar(x_pos, growth_df['current_dividend'], alpha=0.7, 
                       label='Current Dividend', color='blue')
        axes[0, 1].bar(x_pos, growth_df['projected_5_year_dividend'], alpha=0.7, 
                       label='Projected 5-Year', color='lightblue')
        axes[0, 1].set_title('Current vs Projected Dividends (5 Years)')
        axes[0, 1].set_ylabel('Annual Dividend ($)')
        axes[0, 1].set_xticks(x_pos)
        axes[0, 1].set_xticklabels(growth_df['symbol'], rotation=45)
        axes[0, 1].legend()
        
        axes[1, 0].bar(growth_df['symbol'], growth_df['growth_consistency'], 
                       color='purple', alpha=0.7)
        axes[1, 0].set_title('Dividend Growth Consistency Score')
        axes[1, 0].set_ylabel('Consistency Score (0-100)')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].axhline(y=70, color='green', linestyle='--', alpha=0.5, label='Good Threshold')
        axes[1, 0].legend()
        
        portfolio_potential = growth_analyzer.calculate_portfolio_growth_potential()
        if portfolio_potential:
            labels = ['Current Income', '5-Year Projected']
            values = [portfolio_potential['current_annual_income'], 
                     portfolio_potential['projected_5_year_income']]
            
            axes[1, 1].bar(labels, values, color=['orange', 'red'], alpha=0.7)
            axes[1, 1].set_title('Portfolio Income Growth Projection')
            axes[1, 1].set_ylabel('Annual Income ($)')
            
            for i, v in enumerate(values):
                axes[1, 1].text(i, v + max(values)*0.01, f'${v:,.0f}', 
                               ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('dividend_growth_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()

def main():
    print("=== Dividend Yield Calculator with Growth Analysis ===\n")
    
    calculator = DividendCalculator()
    growth_analyzer = DividendGrowthAnalyzer(calculator)
    
    print("Loading sample data...")
    create_sample_data(calculator)
    
    print("\n1. Individual Stock Analysis:")
    sample_symbols = ["AAPL", "JNJ", "KO", "CVX", "O"]
    
    for symbol in sample_symbols:
        stock = calculator.stocks[symbol]
        yield_pct = calculator.calculate_dividend_yield(symbol)
        growth_rate = calculator.get_dividend_growth_rate(symbol)
        sustainability = calculator.analyze_dividend_sustainability(symbol)
        
        print(f"\n{symbol} - {stock.company_name}")
        print(f"  Current Price: ${stock.current_price:.2f}")
        print(f"  Annual Dividend: ${stock.annual_dividend:.2f}")
        print(f"  Dividend Yield: {yield_pct:.2f}%")
        print(f"  Dividend Growth Rate: {growth_rate:.2f}%")
        print(f"  Sustainability Score: {sustainability['sustainability_score']:.0f}/100 ({sustainability['sustainability_level']})")
    
    print(f"\n2. Portfolio Overview:")
    portfolio_analysis = calculator.calculate_portfolio_yield()
    
    print(f"Total Investment: ${portfolio_analysis['total_investment']:,.2f}")
    print(f"Annual Dividend Income: ${portfolio_analysis['annual_income']:,.2f}")
    print(f"Portfolio Weighted Yield: {portfolio_analysis['weighted_yield']:.2f}%")
    
    print(f"\n3. Dividend Growth Analysis:")
    growth_df = growth_analyzer.get_portfolio_growth_analysis()
    
    if not growth_df.empty:
        print("Portfolio Growth Metrics:")
        for _, row in growth_df.iterrows():
            print(f"\n{row['symbol']} - {row['company']}")
            print(f"  5-Year CAGR: {row['cagr_5_year']:.2f}%")
            print(f"  Growth Consistency: {row['growth_consistency']:.1f}/100")
            print(f"  Consecutive Increases: {row['consecutive_increases']} years")
            print(f"  Current Dividend: ${row['current_dividend']:.2f}")
            print(f"  Projected 5-Year Dividend: ${row['projected_5_year_dividend']:.2f}")
            if row['is_aristocrat']:
                print(f"  Status: Dividend Aristocrat ⭐")
            if row['is_king']:
                print(f"  Status: Dividend King 👑")
    
    print(f"\n4. Dividend Aristocrats & Kings:")
    aristocrats_kings = growth_analyzer.get_aristocrats_and_kings()
    
    if aristocrats_kings['dividend_kings']:
        print("Dividend Kings (50+ years of increases):")
        for king in aristocrats_kings['dividend_kings']:
            print(f"  {king['symbol']} - {king['company']}: {king['consecutive_increases']} years, {king['current_yield']:.2f}% yield")
    
    if aristocrats_kings['dividend_aristocrats']:
        print("Dividend Aristocrats (25+ years of increases):")
        for aristocrat in aristocrats_kings['dividend_aristocrats']:
            print(f"  {aristocrat['symbol']} - {aristocrat['company']}: {aristocrat['consecutive_increases']} years, {aristocrat['current_yield']:.2f}% yield")
    
    print(f"\n5. Portfolio Growth Potential:")
    growth_potential = growth_analyzer.calculate_portfolio_growth_potential()
    
    if growth_potential:
        print(f"Current Annual Income: ${growth_potential['current_annual_income']:,.2f}")
        print(f"Projected 5-Year Income: ${growth_potential['projected_5_year_income']:,.2f}")
        print(f"Income Growth CAGR: {growth_potential['income_growth_cagr']:.2f}%")
        print(f"Current Yield on Cost: {growth_potential['current_yield_on_cost']:.2f}%")
        print(f"Projected Yield on Cost: {growth_potential['projected_yield_on_cost']:.2f}%")
        
        income_increase = growth_potential['projected_5_year_income'] - growth_potential['current_annual_income']
        print(f"Expected Income Increase: ${income_increase:,.2f} over 5 years")
    
    print(f"\n6. Sector Analysis:")
    sector_df = calculator.get_sector_analysis()
    
    for _, row in sector_df.iterrows():
        print(f"\n{row['sector']}:")
        print(f"  Investment: ${row['total_investment']:,.2f}")
        print(f"  Annual Income: ${row['annual_income']:,.2f}")
        print(f"  Average Yield: {row['average_yield']:.2f}%")
        print(f"  Stocks: {row['stocks']}")
    
    print(f"\n7. Upcoming Dividend Calendar (Next 3 Months):")
    calendar = calculator.get_dividend_calendar(3)
    
    if not calendar.empty:
        for _, row in calendar.head(10).iterrows():
            print(f"  {row['ex_date'].strftime('%Y-%m-%d')} - {row['symbol']}: ${row['expected_payment']:.2f}")
    else:
        print("  No upcoming dividends in the next 3 months.")
    
    print(f"\n8. High-Growth Dividend Stocks:")
    high_growth_stocks = []
    for symbol, stock in calculator.stocks.items():
        try:
            metrics = growth_analyzer.analyze_dividend_growth(symbol)
            if metrics.cagr_5_year > 5.0:
                high_growth_stocks.append((symbol, stock.company_name, metrics.cagr_5_year))
        except:
            continue
    
    high_growth_stocks.sort(key=lambda x: x[2], reverse=True)
    for symbol, name, cagr in high_growth_stocks:
        print(f"  {symbol} - {name}: {cagr:.2f}% CAGR")
    
    print(f"\n9. Generating visualizations...")
    create_visualizations(calculator)
    print("Dividend analysis charts saved as 'dividend_analysis.png'")
    
    create_growth_visualizations(calculator, growth_analyzer)
    print("Dividend growth analysis charts saved as 'dividend_growth_analysis.png'")
    
    print(f"\nDividend calculator with growth analysis completed!")

if __name__ == "__main__":
    main()