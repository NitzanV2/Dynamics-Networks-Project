Below is a formal, organized summary of each environment variant used in our simulations. All variants share the same underlying meaning space—an array of CIELAB coordinates—and differ only in how the **cognitive source** $p(m)$ is constructed.

---

## 1. Uniform Environment

**Definition**
A baseline environment in which every color meaning is equally likely.

**Distribution Construction**

* Let **N** be the number of meanings (i.e. rows in the CIELAB data).
* Set

  $$
    p(m_i) \;=\; \frac{1}{N}
    \quad\forall\,i=1,\dots,N.
  $$

**Key Characteristics**

* **No bias** toward any hue or chroma.
* Serves as a control to assess the effect of introducing biases elsewhere.

---

## 2. Beach Environment

**Definition**
Models a coastal scene, where “beach-blue” hues (water, sky, bright sand) are more salient.

**Distribution Construction**

1. Compute the 75th percentile of the **b\*** channel across all meanings:
   $\tau_{b} = \mathrm{percentile}_{75}\bigl(\{b^*_i\}\bigr).$
2. Define a mask

   $$
     m_i =
     \begin{cases}
       1 & b^*_i \ge \tau_{b},\\
       0 & \text{otherwise}.
     \end{cases}
   $$
3. Assign raw weights

   $$
     w_i = 
       \begin{cases}
         W & \text{if }m_i=1,\\
         1 & \text{if }m_i=0,
       \end{cases}
   $$

   with default $W=5.0$.
4. Normalize
   $\displaystyle p(m_i)=w_i\big/ \sum_j w_j.$

**Key Characteristics**

* Colors with high $b^*$ (“beach blues”) receive a 5× boost.
* Emphasizes the communicative need for those hues.

---

## 3. Forest Environment

**Definition**
Represents a woodland scene, emphasizing foliage greens.

**Distribution Construction**

1. Compute the 25th percentile of the **a\*** channel:
   $\tau_{a} = \mathrm{percentile}_{25}\bigl(\{a^*_i\}\bigr).$
2. Mask

   $$
     m_i =
     \begin{cases}
       1 & a^*_i \le \tau_{a},\\
       0 & \text{otherwise}.
     \end{cases}
   $$
3. Raw weights

   $$
     w_i = 
       \begin{cases}
         W & m_i=1,\\
         1 & m_i=0,
       \end{cases}
   $$

   with $W=5.0$.
4. Normalize to obtain $p(m)$.

**Key Characteristics**

* Darker greens (low $a^*$) are 5× more probable.
* Mimics high frequency of foliage in forested environments.

---

## 4. Sunset Environment

**Definition**
Captures warm, radiant hues typical at dusk—deep reds and golden yellows.

**Distribution Construction**

1. Compute 75th percentiles:
   $\tau_{a}=\mathrm{percentile}_{75}(\{a^*_i\}),\quad \tau_{b}=\mathrm{percentile}_{75}(\{b^*_i\}).$
2. Mask

   $$
     m_i =
     \begin{cases}
       1 & \bigl(a^*_i \ge \tau_{a}\bigr)\;\lor\;\bigl(b^*_i \ge \tau_{b}\bigr),\\
       0 & \text{otherwise}.
     \end{cases}
   $$
3. Raw weights $w_i = W$ if $m_i=1$, else $1$, with default $W=5.0$.
4. Normalize to yield $p(m)$.

**Key Characteristics**

* Both intense reds ($a^*$) and yellows ($b^*$) are highlighted.
* Suitable for simulating communicative needs at golden hour.

---

## 5. Urban Environment

**Definition**
Reflects a built landscape dominated by neutral, low-chroma tones (concrete, asphalt).

**Distribution Construction**

1. Compute “chroma” for each meaning:

   $$
     \chi_i = \sqrt{(a^*_i)^2 + (b^*_i)^2}.
   $$
2. Compute the 25th percentile: $\tau_{\chi} = \mathrm{percentile}_{25}(\{\chi_i\}).$
3. Mask

   $$
     m_i =
     \begin{cases}
       1 & \chi_i \le \tau_{\chi},\\
       0 & \text{otherwise}.
     \end{cases}
   $$
4. Assign raw weights $w_i = W$ if $m_i=1$, else 1, with $W=5.0$.
5. Normalize to obtain $p(m)$.

**Key Characteristics**

* Emphasizes low-saturation grays and neutrals.
* Models common color usage in man-made settings.

---

### Summary Table

| Environment | Bias Criterion                          | Percentile | Weight Boost | Dominant Hues        |
| ----------- | --------------------------------------- | ---------- | ------------ | -------------------- |
| Uniform     | None                                    | —          | —            | All equally          |
| Beach       | High $b^*$ (blue channel)               | 75th       | 5.0×         | Blues, bright sands  |
| Forest      | Low $a^*$ (green channel)               | 25th       | 5.0×         | Dark greens          |
| Sunset      | High $a^*$ or high $b^*$ (reds/yellows) | 75th       | 5.0×         | Reds, oranges, golds |
| Urban       | Low chroma $\sqrt{a^{*2}+b^{*2}}$       | 25th       | 5.0×         | Grays, neutrals      |

Each variant thus skews the underlying uniform meaning distribution toward colors that are most characteristic of the target scenario, allowing us to study how communicative pressures shape emergent color categories under different environmental statistics.
