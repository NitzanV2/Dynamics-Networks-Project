## 1. Uniform Environment

**Definition:**  
A baseline environment in which every color meaning is equally likely.

**Distribution Construction:**  
1. Let \(N\) be the number of meanings (i.e., rows in the CIELAB data).  
2. For all \(i=1,\dots,N\), set  
   \[
     p(m_i) \;=\; \frac{1}{N}.
   \]

**Key Characteristics:**  
- No bias toward any hue or chroma.  
- Serves as a control to assess the effect of introducing biases elsewhere.

---

## 2. Beach Environment

**Definition:**  
Models a coastal scene, where “beach-blue” hues (water, sky, bright sand) are more salient.

**Distribution Construction:**  
1. Compute the 75th percentile of the \(b^*\) channel:  
   \(\tau_b = \mathrm{percentile}_{75}\bigl(\{b^*_i\}\bigr).\)  
2. Define a mask  
   \[
     m_i =
     \begin{cases}
       1, & b^*_i \ge \tau_b,\\
       0, & \text{otherwise}.
     \end{cases}
   \]  
3. Assign raw weights  
   \[
     w_i =
     \begin{cases}
       W, & m_i = 1,\\
       1, & m_i = 0,
     \end{cases}
   \]
   with default \(W = 5.0\).  
4. Normalize  
   \[
     p(m_i) = \frac{w_i}{\sum_{j=1}^N w_j}.
   \]

**Key Characteristics:**  
- High \(b^*\) values (“beach blues”) receive a \(5\times\) boost.  
- Emphasizes the communicative need for those hues.

---

## 3. Forest Environment

**Definition:**  
Represents a woodland scene, emphasizing foliage greens.

**Distribution Construction:**  
1. Compute the 25th percentile of the \(a^*\) channel:  
   \(\tau_a = \mathrm{percentile}_{25}\bigl(\{a^*_i\}\bigr).\)  
2. Define a mask  
   \[
     m_i =
     \begin{cases}
       1, & a^*_i \le \tau_a,\\
       0, & \text{otherwise}.
     \end{cases}
   \]  
3. Assign raw weights  
   \[
     w_i =
     \begin{cases}
       W, & m_i = 1,\\
       1, & m_i = 0,
     \end{cases}
   \]
   with \(W = 5.0\).  
4. Normalize  
   \[
     p(m_i) = \frac{w_i}{\sum_{j=1}^N w_j}.
   \]

**Key Characteristics:**  
- Low \(a^*\) values (darker greens) are \(5\times\) more probable.  
- Mimics high frequency of foliage in forested environments.

---

## 4. Sunset Environment

**Definition:**  
Captures warm, radiant hues typical at dusk—deep reds and golden yellows.

**Distribution Construction:**  
1. Compute 75th percentiles:  
   \(\tau_a = \mathrm{percentile}_{75}(\{a^*_i\}),\quad \tau_b = \mathrm{percentile}_{75}(\{b^*_i\}).\)  
2. Define a mask  
   \[
     m_i =
     \begin{cases}
       1, & a^*_i \ge \tau_a \;\lor\; b^*_i \ge \tau_b,\\
       0, & \text{otherwise}.
     \end{cases}
   \]  
3. Assign raw weights  
   \[
     w_i =
     \begin{cases}
       W, & m_i = 1,\\
       1, & m_i = 0,
     \end{cases}
   \]
   with \(W = 5.0\).  
4. Normalize  
   \[
     p(m_i) = \frac{w_i}{\sum_{j=1}^N w_j}.
   \]

**Key Characteristics:**  
- Highlights intense reds (\(a^*\)) and yellows (\(b^*\)).  
- Suitable for simulating communicative needs at golden hour.

---

## 5. Urban Environment

**Definition:**  
Reflects a built landscape dominated by neutral, low-chroma tones (concrete, asphalt).

**Distribution Construction:**  
1. Compute chroma for each meaning:  
   \[
     \chi_i = \sqrt{(a^*_i)^2 + (b^*_i)^2}.
   \]  
2. Compute the 25th percentile:  
   \(\tau_\chi = \mathrm{percentile}_{25}\bigl(\{\chi_i\}\bigr).\)  
3. Define a mask  
   \[
     m_i =
     \begin{cases}
       1, & \chi_i \le \tau_\chi,\\
       0, & \text{otherwise}.
     \end{cases}
   \]  
4. Assign raw weights  
   \[
     w_i =
     \begin{cases}
       W, & m_i = 1,\\
       1, & m_i = 0,
     \end{cases}
   \]
   with \(W = 5.0\).  
5. Normalize  
   \[
     p(m_i) = \frac{w_i}{\sum_{j=1}^N w_j}.
   \]

**Key Characteristics:**  
- Emphasizes low-saturation grays and neutrals.  
- Models common color usage in man-made settings.
