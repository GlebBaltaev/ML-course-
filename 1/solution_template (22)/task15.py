from typing import Any, List


def hello(name: str = None) -> str:
    if ((name == "") or (name == None)): return "Hello!"
    return f"Hello, {name}!"

    


def int_to_roman(num: int) -> str:
    string = ""
    while (num > 0):
        if ((num - 1000) >= 0): 
            num -= 1000
            string += 'M'
        elif ((num - 900) >= 0):
            num -= 900
            string += "CM"
        elif ((num - 500) >= 0):
            num -= 500
            string += 'D'
        elif ((num - 400) >= 0):
            num -= 400
            string += "CD"
        elif ((num - 100) >= 0):
            num -= 100
            string += 'C'
        elif ((num - 90) >= 0):
            num -= 90
            string += "XC"
        elif ((num - 50) >= 0):
            num -= 50
            string += 'L'
        elif ((num - 40) >= 0):
            num -= 40
            string += "XL"
        elif ((num - 10) >= 0):
            num -= 10
            string += "X"
        elif ((num - 9) >= 0):
            num -= 9
            string += "IX"
        elif  ((num - 5) >= 0):
            num -= 5
            string += "V"
        elif ((num - 4) >= 0):
            num -= 4
            string += "IV"
        elif ((num - 1) >= 0):
            num -= 1
            string += "I"
    return string




def longest_common_prefix(strs_input: List[str]) -> str:
    if not strs_input: return ""
    L = strs_input
    L = [s.lstrip() for s in L]
    shortest = min(L, key=len)
    for i in range(len(shortest)):
        if any(s[i] != shortest[i] for s in L):
            return shortest[:i]
    return shortest


def IsPrime(n):
    d = 2
    while d * d <= n and n % d != 0:
        d += 1
    return d * d > n

def primes():
    n = 2
    while True:
        if IsPrime(n): yield n
        n += 1


class BankCard:
    def __init__(self, total_sum, balance_limit: int = None):
        self.total_sum = total_sum 
        self.balance_limit = balance_limit

    def __call__(self, n):
        if (self.total_sum >= n):
            self.total_sum -= n
            print(f"You spent {n} dollars.")
        else:
            raise ValueError('Not enough money to spend sum_spent dollars.')
    
    def __str__(self):
        return "To learn the balance call balance."
    
    @property
    def balance(self):
        if (self.balance_limit is not None):
            if(self.balance_limit - 1 < 0):
                raise ValueError('Balance check limits exceeded.')
            self.balance_limit -= 1
        return self.total_sum
    
    def __add__(self, other):
        if ((self.balance_limit is not None) and (other.balance_limit is not None)):
            return BankCard(self.total_sum + other.total_sum, self.balance_limit if (self.balance_limit > other.balance_limit) else other.balance_limit)
        else:
            return BankCard(self.total_sum + other.total_sum, None)
    
    def put(self, n):
        self.total_sum += n
        print(f"You put {n} dollars.")

   
   
        




